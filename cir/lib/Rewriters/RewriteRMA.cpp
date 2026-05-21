#include "OpenSHMEMCIR/OpenSHMEMCIR.h"
#include "Utils.h"

#include "mlir/Dialect/OpenSHMEM/IR/OpenSHMEM.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"
#include "clang/CIR/Dialect/IR/CIRDialect.h"

using namespace mlir;
using namespace mlir::openshmem;

namespace mlir {
namespace openshmem {
namespace cir {

// Extract the MLIR element type from a CIR pointer operand.
// !cir.ptr<!s32i> → i32,  !cir.ptr<!s64i> → i64, etc.
// Falls back to i8 for void/opaque pointers (routes to byte-level shmem_putmem).
static Type getRMAElementType(Value ptrVal, MLIRContext *ctx) {
  if (auto cirPtr = mlir::dyn_cast<::cir::PointerType>(ptrVal.getType())) {
    Type pointee = cirPtr.getPointee();
    if (auto intTy = mlir::dyn_cast<::cir::IntType>(pointee))
      return IntegerType::get(ctx, intTy.getWidth());
    if (pointee.isF32() || pointee.isF64())
      return pointee;
    if (mlir::isa<::cir::LongDoubleType>(pointee))
      return Float80Type::get(ctx);
  }
  return IntegerType::get(ctx, 8); // i8 → shmem_putmem
}

// Helper function to create symmetric memref with element type derived from ptr
static MemRefType createSymmetricMemRefType(MLIRContext *ctx) {
  auto symmetricMemSpace = openshmem::SymmetricMemorySpaceAttr::get(ctx);
  auto elementType = IntegerType::get(ctx, 8);
  return MemRefType::get({ShapedType::kDynamic}, elementType,
                         MemRefLayoutAttrInterface{}, symmetricMemSpace);
}

// Convert a CIR pointer to a typed symmetric memref.
static Value convertPtrToMemRef(Value ptr, Location loc,
                                PatternRewriter &rewriter) {
  auto *ctx = rewriter.getContext();
  auto symmetricMemSpace = openshmem::SymmetricMemorySpaceAttr::get(ctx);
  Type elementType = getRMAElementType(ptr, ctx);
  auto memRefType =
      MemRefType::get({ShapedType::kDynamic}, elementType,
                      MemRefLayoutAttrInterface{}, symmetricMemSpace);
  return rewriter.create<UnrealizedConversionCastOp>(loc, memRefType, ptr)
      .getResult(0);
}

// Helper function to convert CIR int to index
static Value convertToIndex(Value val, Location loc,
                            PatternRewriter &rewriter) {
  auto indexType = rewriter.getIndexType();
  return rewriter.create<UnrealizedConversionCastOp>(loc, indexType, val)
      .getResult(0);
}

// Helper function to convert CIR int to i32
static Value convertToI32(Value val, Location loc, PatternRewriter &rewriter) {
  auto i32Type = rewriter.getI32Type();
  return rewriter.create<UnrealizedConversionCastOp>(loc, i32Type, val)
      .getResult(0);
}

// Helper function to convert CIR pointer to context type
static Value convertToCtx(Value val, Location loc, PatternRewriter &rewriter) {
  auto ctxType = openshmem::CtxType::get(rewriter.getContext());
  return rewriter.create<UnrealizedConversionCastOp>(loc, ctxType, val)
      .getResult(0);
}

// Convert a LOCAL (non-symmetric) CIR pointer to a plain memref<?xi8>.
// This is used for call-site buffers in putmem/getmem that live in local memory,
// NOT in the symmetric heap.  RMAOpsToLLVM needs a memref type to extract the
// base pointer; no memory-space attribute is added here.
static Value convertLocalPtrToMemRef(Value ptr, Location loc,
                                     PatternRewriter &rewriter) {
  auto memRefType = MemRefType::get({ShapedType::kDynamic},
                                    IntegerType::get(rewriter.getContext(), 8));
  return rewriter.create<UnrealizedConversionCastOp>(loc, memRefType, ptr)
      .getResult(0);
}

// Returns true if callee is a generic or typed variant of the given RMA suffix.
// e.g. matchesTypedRMA("shmem_int_put", "put") → true
//      matchesTypedRMA("shmem_put", "put") → true
//      matchesTypedRMA("shmem_put_nbi", "put") → false  (excluded by suffix)
//      matchesTypedRMA("shmem_ctx_put", "put") → false  (excluded by _ctx_)
static bool matchesTypedRMA(StringRef callee, StringRef opSuffix) {
  return callee.starts_with("shmem_") &&
         callee.ends_with(("_" + opSuffix).str()) &&
         !callee.contains("_ctx_");
}

} // namespace cir
} // namespace openshmem
} // namespace mlir

//===----------------------------------------------------------------------===//
// CIR RMA Patterns
//===----------------------------------------------------------------------===//

// Put operation — matches shmem_put and typed variants (shmem_int_put, shmem_long_put, …)
class ConvertPutPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || !openshmem::cir::matchesTypedRMA(callee.value(), "put"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto dest =
        openshmem::cir::convertPtrToMemRef(operands[0], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto nelems =
        openshmem::cir::convertToIndex(operands[2], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::PutOp>(op, dest, src, nelems, pe);
    return success();
  }
};

// Non-blocking Put operation — matches shmem_put_nbi and typed variants
class ConvertPutNbiPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || !openshmem::cir::matchesTypedRMA(callee.value(), "put_nbi"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto dest =
        openshmem::cir::convertPtrToMemRef(operands[0], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto nelems =
        openshmem::cir::convertToIndex(operands[2], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::PutNbiOp>(op, dest, src, nelems, pe);
    return success();
  }
};




// Generic Get operation
// Get operation — matches shmem_get and typed variants (shmem_int_get, shmem_long_get, …)
class ConvertGetPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || !openshmem::cir::matchesTypedRMA(callee.value(), "get"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto dest =
        openshmem::cir::convertPtrToMemRef(operands[0], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto nelems =
        openshmem::cir::convertToIndex(operands[2], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::GetOp>(op, dest, src, nelems, pe);
    return success();
  }
};




// Non-blocking Get operation
// Non-blocking Get operation — matches shmem_get_nbi and typed variants
class ConvertGetNbiPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || !openshmem::cir::matchesTypedRMA(callee.value(), "get_nbi"))
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    auto dest =
        openshmem::cir::convertPtrToMemRef(operands[0], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto nelems =
        openshmem::cir::convertToIndex(operands[2], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::GetNbiOp>(op, dest, src, nelems, pe);
    return success();
  }
};




// Putmem operation (byte-level)
class ConvertPutmemPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_putmem")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    // dest: remote symmetric buffer; src: local caller buffer
    auto dest =
        openshmem::cir::convertPtrToMemRef(operands[0], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertLocalPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto size =
        openshmem::cir::convertToIndex(operands[2], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::PutmemOp>(op, dest, src, size, pe);
    return success();
  }
};

// Non-blocking Putmem operation
class ConvertPutmemNbiPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_putmem_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    // dest: remote symmetric buffer; src: local caller buffer
    auto dest =
        openshmem::cir::convertPtrToMemRef(operands[0], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertLocalPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto nelems =
        openshmem::cir::convertToIndex(operands[2], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::PutmemNbiOp>(op, dest, src, nelems, pe);
    return success();
  }
};

// Getmem operation (byte-level)
class ConvertGetmemPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_getmem")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    // dest: local caller buffer; src: remote symmetric buffer
    auto dest =
        openshmem::cir::convertLocalPtrToMemRef(operands[0], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto size =
        openshmem::cir::convertToIndex(operands[2], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::GetmemOp>(op, dest, src, size, pe);
    return success();
  }
};

// Non-blocking Getmem operation
class ConvertGetmemNbiPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_getmem_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 4)
      return failure();

    // dest: local caller buffer; src: remote symmetric buffer
    auto dest =
        openshmem::cir::convertLocalPtrToMemRef(operands[0], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto nelems =
        openshmem::cir::convertToIndex(operands[2], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[3], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::GetmemNbiOp>(op, dest, src, nelems, pe);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Context-aware RMA Patterns
//===----------------------------------------------------------------------===//

// Context-aware Put operation
class ConvertCtxPutPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_ctx_put")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto ctx = openshmem::cir::convertToCtx(operands[0], op.getLoc(), rewriter);
    auto dest =
        openshmem::cir::convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nelems =
        openshmem::cir::convertToIndex(operands[3], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[4], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::CtxPutOp>(op, ctx, dest, src, nelems,
                                                     pe);
    return success();
  }
};

// Context-aware non-blocking Put operation
class ConvertCtxPutNbiPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_ctx_put_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto ctx = openshmem::cir::convertToCtx(operands[0], op.getLoc(), rewriter);
    auto dest =
        openshmem::cir::convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nelems =
        openshmem::cir::convertToIndex(operands[3], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[4], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::CtxPutNbiOp>(op, ctx, dest, src,
                                                        nelems, pe);
    return success();
  }
};

// Context-aware Get operation
class ConvertCtxGetPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_ctx_get")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto ctx = openshmem::cir::convertToCtx(operands[0], op.getLoc(), rewriter);
    auto dest =
        openshmem::cir::convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nelems =
        openshmem::cir::convertToIndex(operands[3], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[4], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::CtxGetOp>(op, ctx, dest, src, nelems,
                                                     pe);
    return success();
  }
};

// Context-aware non-blocking Get operation
class ConvertCtxGetNbiPattern : public OpRewritePattern<::cir::CallOp> {
public:
  using OpRewritePattern<::cir::CallOp>::OpRewritePattern;

  LogicalResult matchAndRewrite(::cir::CallOp op,
                                PatternRewriter &rewriter) const override {
    auto callee = op.getCallee();
    if (!callee || callee.value() != "shmem_ctx_get_nbi")
      return failure();

    auto operands = op.getOperands();
    if (operands.size() != 5)
      return failure();

    auto ctx = openshmem::cir::convertToCtx(operands[0], op.getLoc(), rewriter);
    auto dest =
        openshmem::cir::convertPtrToMemRef(operands[1], op.getLoc(), rewriter);
    auto src =
        openshmem::cir::convertPtrToMemRef(operands[2], op.getLoc(), rewriter);
    auto nelems =
        openshmem::cir::convertToIndex(operands[3], op.getLoc(), rewriter);
    auto pe = openshmem::cir::convertToI32(operands[4], op.getLoc(), rewriter);

    rewriter.replaceOpWithNewOp<openshmem::CtxGetNbiOp>(op, ctx, dest, src,
                                                        nelems, pe);
    return success();
  }
};

//===----------------------------------------------------------------------===//
// Pattern Population
//===----------------------------------------------------------------------===//

namespace mlir {
namespace openshmem {
namespace cir {

void populateCIRToOpenSHMEMRMAPatterns(RewritePatternSet &patterns) {
  // Basic RMA patterns
  patterns.add<ConvertPutPattern>(patterns.getContext());
  patterns.add<ConvertPutNbiPattern>(patterns.getContext());
  patterns.add<ConvertGetPattern>(patterns.getContext());
  patterns.add<ConvertGetNbiPattern>(patterns.getContext());

  // Byte-level RMA patterns
  patterns.add<ConvertPutmemPattern>(patterns.getContext());
  patterns.add<ConvertPutmemNbiPattern>(patterns.getContext());
  patterns.add<ConvertGetmemPattern>(patterns.getContext());
  patterns.add<ConvertGetmemNbiPattern>(patterns.getContext());

  // Context-aware RMA patterns
  patterns.add<ConvertCtxPutPattern>(patterns.getContext());
  patterns.add<ConvertCtxPutNbiPattern>(patterns.getContext());
  patterns.add<ConvertCtxGetPattern>(patterns.getContext());
  patterns.add<ConvertCtxGetNbiPattern>(patterns.getContext());
}

} // namespace cir
} // namespace openshmem
} // namespace mlir
