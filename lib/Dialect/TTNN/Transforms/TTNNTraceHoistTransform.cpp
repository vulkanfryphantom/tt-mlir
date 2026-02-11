// SPDX-FileCopyrightText: (c) 2025 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

#include "ttmlir/Dialect/TTCore/IR/Utils.h"
#include "ttmlir/Dialect/TTIR/IR/TTIROps.h"
#include "ttmlir/Dialect/TTNN/IR/TTNNOps.h"
#include "ttmlir/Dialect/TTNN/IR/TTNNOpsAttrs.h"
#include "ttmlir/Dialect/TTNN/Transforms/Passes.h"
#include "ttmlir/Dialect/TTNN/Types/Types.h"
#include "ttmlir/Dialect/TTNN/Utils/TransformUtils.h"
#include "ttmlir/Dialect/TTNN/Utils/Utils.h"
#include "ttmlir/FunctionTypes.h"
#include "ttmlir/Utils.h"
#include <atomic>
#include <mlir/IR/BuiltinTypes.h>

namespace mlir::tt::ttnn {
#define GEN_PASS_DEF_TTNNTRACEHOISTTRANSFORM
#include "ttmlir/Dialect/TTNN/Transforms/Passes.h.inc"

using TraceSmallString = llvm::SmallString<64>;

class TTNNTraceHoistTransform
    : public impl::TTNNTraceHoistTransformBase<TTNNTraceHoistTransform> {
public:
  using impl::TTNNTraceHoistTransformBase<
      TTNNTraceHoistTransform>::TTNNTraceHoistTransformBase;

  void runOnOperation() final {
    mlir::ModuleOp moduleOp = this->getOperation();
    moduleOp.walk([&](func::FuncOp funcOp) {
      if (failed(processFuncOp(funcOp))) {
        signalPassFailure();
      }
    });
  }

private:
  bool shouldHoistOp(Operation *op) {
    bool shouldHoist = true;
    shouldHoist &= !::mlir::isa<func::ReturnOp>(op);
    shouldHoist &= !::mlir::isa<mlir::tt::ttcore::LoadCachedOp>(op);
    shouldHoist &= !::mlir::isa<mlir::tt::ttnn::CaptureOrExecuteTraceOp>(op);
    shouldHoist &= !::mlir::isa<mlir::tt::ttnn::GetDeviceOp>(op);
    shouldHoist &= !::mlir::isa<mlir::tt::ttnn::MeshShardOp>(op);
    shouldHoist &=
        !(op->hasTrait<mlir::tt::ttcore::Trait::TTCoreCreationOpTrait>());
    return shouldHoist;
  }

  std::uint64_t getUniqueTraceFuncIndex() {
    static std::atomic<std::uint64_t> traceFunctionIndex = 0;
    return traceFunctionIndex.fetch_add(1, std::memory_order_relaxed);
  }

  TraceSmallString getTraceFuncName(func::FuncOp funcOp,
                                    uint64_t traceFuncIndex) {
    TraceSmallString traceFuncName("trace");
    traceFuncName.append("_" + std::to_string(traceFuncIndex) + "_");
    traceFuncName.append(funcOp.getName().str());
    return traceFuncName;
  }

  TraceSmallString getCaptureTraceFuncName(func::FuncOp funcOp,
                                           uint64_t traceFuncIndex) {
    TraceSmallString runAndCaptureTraceFuncName;
    runAndCaptureTraceFuncName.append(g_TTNNCaptureTracePrefix);
    runAndCaptureTraceFuncName.append(getTraceFuncName(funcOp, traceFuncIndex));
    return runAndCaptureTraceFuncName;
  }

  TraceSmallString getExecuteTraceFuncName(func::FuncOp funcOp,
                                           uint64_t traceFuncIndex) {
    TraceSmallString executeTraceFuncName;
    executeTraceFuncName.append(g_TTNNExecuteTracePrefix);
    executeTraceFuncName.append(getTraceFuncName(funcOp, traceFuncIndex));
    return executeTraceFuncName;
  }

  // Returns true if the argument should remain on device during trace capture.
  // These arguments (constants, parameters, and KV cache tensors) are persisted
  // on device and used directly without creating temporary slots or
  // transferring through system memory. This avoids unnecessary data movement
  // for:
  // - Constants/parameters: Already on device and immutable
  // - KV cache tensors: Device-native and updated in-place by cache operations
  bool shouldKeepArgOnDevice(func::FuncOp op, size_t argIndex) {
    return ttcore::isConstantOrParameterArgumentType(op, argIndex) ||
           ttcore::isKVCacheArgument(op, argIndex);
  }

  // Collect all inputs and outputs outside the operation set to hoist
  void collectFunctionBoundary(llvm::ArrayRef<Operation *> opsToHoist,
                               llvm::SmallVector<mlir::Value> &inputs,
                               llvm::SmallVector<mlir::Value> &outputs) {

    // Create set for quick lookup
    llvm::SmallPtrSet<Operation *, 16> opSet(opsToHoist.begin(),
                                             opsToHoist.end());
    llvm::SmallPtrSet<mlir::Value, 16> seenInputs;

    // Collect inputs: operands that come from outside the operation set
    for (Operation *op : opsToHoist) {
      for (auto operand : op->getOperands()) {
        if (!::mlir::isa<RankedTensorType>(operand.getType())) {
          continue;
        }
        Operation *definingOp = operand.getDefiningOp();
        if (!definingOp || !opSet.contains(definingOp)) {
          if (seenInputs.insert(operand).second) {
            inputs.push_back(operand);
          }
        }
      }
    }

    llvm::sort(inputs.begin(), inputs.end(), [](mlir::Value a, mlir::Value b) {
      // prioritize block arguments
      // this is ok now since we check that the funcOp has only 1 block
      // should be updated if we support multiple blocks in the future
      if (::mlir::isa<mlir::BlockArgument>(a) &&
          ::mlir::isa<mlir::BlockArgument>(b)) {
        return ::mlir::cast<mlir::BlockArgument>(a).getArgNumber() <
               ::mlir::cast<mlir::BlockArgument>(b).getArgNumber();
      }
      if (::mlir::isa<mlir::BlockArgument>(a)) {
        return true;
      }
      if (::mlir::isa<mlir::BlockArgument>(b)) {
        return false;
      }

      auto aResult = ::mlir::cast<mlir::OpResult>(a);
      auto bResult = ::mlir::cast<mlir::OpResult>(b);

      if (aResult.getOwner() == bResult.getOwner()) {
        return aResult.getResultNumber() < bResult.getResultNumber();
      }
      return aResult.getOwner()->isBeforeInBlock(bResult.getOwner());
    });

    // Collect outputs: results used outside the operation set
    for (Operation *op : opsToHoist) {
      for (auto result : op->getResults()) {
        for (auto &use : result.getUses()) {
          Operation *user = use.getOwner();
          if (!opSet.contains(user)) {
            outputs.push_back(result);
            break;
          }
        }
      }
    }
  }

  llvm::SmallVector<mlir::DictionaryAttr>
  getInputAttrs(MLIRContext *context, llvm::ArrayRef<mlir::Value> inputs) {
    llvm::SmallVector<mlir::DictionaryAttr> inputAttrs;
    for (mlir::Value input : inputs) {
      mlir::DictionaryAttr attrs = mlir::DictionaryAttr::get(context);
      if (mlir::isa<mlir::BlockArgument>(input)) {
        // Inherit the arg attributes from the function
        auto arg = mlir::cast<mlir::BlockArgument>(input);
        if (auto funcOp =
                mlir::dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp())) {
          attrs = funcOp.getArgAttrDict(arg.getArgNumber());
        }
      } else if (mlir::isa<mlir::OpResult>(input)) {
        auto result = mlir::cast<mlir::OpResult>(input);
        Operation *defOp = result.getDefiningOp();
        // If the input is a result of a load cached op
        // Then we can mark it as a constant since it's a consteval result
        if (mlir::isa<mlir::tt::ttcore::LoadCachedOp>(defOp)) {
          llvm::SmallVector<mlir::NamedAttribute> namedAttrs;
          namedAttrs.emplace_back(
              mlir::StringAttr::get(context, ttcore::ArgumentTypeAttr::name),
              ttcore::ArgumentTypeAttr::get(context,
                                            ttcore::ArgumentType::Constant));
          attrs = mlir::DictionaryAttr::get(context, namedAttrs);
        }
      }
      inputAttrs.push_back(attrs);
    }
    return inputAttrs;
  }

  // Creates the trace function
  ::mlir::LogicalResult
  createTraceFunction(func::FuncOp funcOp,
                      llvm::ArrayRef<Operation *> opsToHoist,
                      uint64_t traceFuncIndex) {
    mlir::MLIRContext *context = &this->getContext();
    mlir::OpBuilder builder(context);
    mlir::IRRewriter rewriter(builder);

    llvm::SmallVector<mlir::Value> inputs;
    llvm::SmallVector<mlir::Type> inputTypes;
    llvm::SmallVector<mlir::Value> outputs;
    llvm::SmallVector<mlir::Type> outputTypes;

    collectFunctionBoundary(opsToHoist, inputs, outputs);

    for (mlir::Value input : inputs) {
      inputTypes.push_back(input.getType());
    }
    for (mlir::Value output : outputs) {
      outputTypes.push_back(output.getType());
    }

    llvm::SmallVector<mlir::DictionaryAttr> inputAttrs =
        getInputAttrs(context, inputs);

    TraceSmallString traceFuncName = getTraceFuncName(funcOp, traceFuncIndex);

    auto traceFuncType = builder.getFunctionType(inputTypes, outputTypes);

    // Create the function
    builder.setInsertionPoint(funcOp);
    auto traceFuncOp = builder.create<func::FuncOp>(
        funcOp.getLoc(), traceFuncName, traceFuncType);
    ttmlir::utils::setFunctionType(traceFuncOp,
                                   ttmlir::utils::FunctionType::TraceMain);

    traceFuncOp.setAllArgAttrs(inputAttrs);
    traceFuncOp.setPrivate();

    // Build the body of the new function
    auto *traceFuncEntryBlock = traceFuncOp.addEntryBlock();
    builder.setInsertionPointToStart(traceFuncEntryBlock);

    // maps original input values to trace function input
    // arguments/intermediates
    llvm::DenseMap<mlir::Value, mlir::Value> valueMap;
    for (size_t i = 0; i < inputs.size(); i++) {
      valueMap.insert({inputs[i], traceFuncOp.getArgument(i)});
    }

    for (Operation *op : opsToHoist) {
      // clone the operation into the trace function
      Operation *clonedOp = builder.clone(*op);

      // Update the op's operands with trace function input arguments
      for (size_t i = 0; i < clonedOp->getNumOperands(); i++) {
        auto originalOperand = op->getOperand(i);
        auto it = valueMap.find(originalOperand);
        if (it != valueMap.end()) {
          clonedOp->setOperand(i, it->second);
          continue;
        }
        // Special case where an op has a device operand.
        // In this case, we need to insert a GetDeviceOp within the trace
        // function. The verifier will ensure that this device matches the
        // device of the trace op.
        if (::mlir::isa<DeviceType>(originalOperand.getType())) {
          auto device = utils::getOrInsertDevice(rewriter, clonedOp);
          clonedOp->setOperand(i, device);
          continue;
        }
        return funcOp.emitError("Could not map operand in hoisted function");
      }

      // Update the op's results with trace function op output result
      for (size_t i = 0; i < op->getNumResults(); i++) {
        valueMap[op->getResult(i)] = clonedOp->getResult(i);
      }
    }

    // Finally, we need to add a return operation to the trace function
    llvm::SmallVector<mlir::Value> returnValues;
    for (mlir::Value output : outputs) {
      auto it = valueMap.find(output);
      if (it != valueMap.end()) {
        returnValues.push_back(it->second);
      } else {
        return funcOp.emitError(
            "Could not map output value in hoisted function");
      }
    }
    builder.create<func::ReturnOp>(funcOp.getLoc(), returnValues);

    return mlir::success();
  }

  mlir::LogicalResult
  createRunAndCaptureTraceFunction(func::FuncOp funcOp,
                                   uint64_t traceFuncIndex) {
    mlir::MLIRContext *context = &this->getContext();
    mlir::OpBuilder builder(context);
    mlir::IRRewriter rewriter(builder);

    TraceSmallString traceFuncName = getTraceFuncName(funcOp, traceFuncIndex);
    ModuleOp moduleOp = funcOp->getParentOfType<ModuleOp>();
    func::FuncOp traceFunc = moduleOp.lookupSymbol<func::FuncOp>(traceFuncName);
    if (!traceFunc) {
      return funcOp.emitError("Could not find trace function with name: " +
                              traceFuncName);
    }

    // For trace, input types must be on host (system memory).
    llvm::SmallVector<mlir::Type> inputTypes;
    llvm::SmallVector<mlir::Type> traceInputSlotTypes;
    for (size_t i = 0; i < traceFunc.getNumArguments(); i++) {
      mlir::Value traceFuncArg = traceFunc.getArgument(i);

      RankedTensorType originalRankedTensorType =
          mlir::cast<RankedTensorType>(traceFuncArg.getType());
      TTNNLayoutAttr originalLayoutAttr =
          mlir::cast<TTNNLayoutAttr>(originalRankedTensorType.getEncoding());

      // Constants/parameters must be on device and they are already persisted
      // trace input slots.
      if (shouldKeepArgOnDevice(traceFunc, i)) {
        assert(originalLayoutAttr.getBufferType() == ttnn::BufferType::DRAM &&
               "Constant/parameter arguments must be on device memory.");
        inputTypes.push_back(traceFuncArg.getType());
        traceInputSlotTypes.push_back(traceFuncArg.getType());
        continue;
      }

      // Input arguments must be on host, hence we need to create new types with
      // system memory for the trace function inputs, and create //
      // corresponding device types for the trace input slots.
      TTNNLayoutAttr inputArgHostLayoutAttr =
          originalLayoutAttr.withBufferType(BufferType::SystemMemory);
      RankedTensorType inputArgType = utils::RankedTensorTypeFactory::create(
          originalRankedTensorType, inputArgHostLayoutAttr);

      inputTypes.push_back(inputArgType);

      // Create the new layout attribute with the DRAM/Interleaved for
      // traceInputSlotTypes.
      TTNNLayoutAttr dramTraceInputSlotLayoutAttr =
          originalLayoutAttr.withBufferType(BufferType::DRAM)
              .withMemoryLayout(TensorMemoryLayout::Interleaved);

      // Create the new output result type with the updated data type and
      // layout.
      RankedTensorType dramTraceInputSlotType =
          utils::RankedTensorTypeFactory::create(originalRankedTensorType,
                                                 dramTraceInputSlotLayoutAttr);
      traceInputSlotTypes.push_back(
          dramTraceInputSlotType); // Store original for slots
    }

    // output types are: traceId, actual outputs, trace input slots, trace
    // output slots
    llvm::SmallVector<mlir::Type> outputTypes;

    outputTypes.push_back(utils::getTraceIdType(context));

    // Original output types for actual outputs
    for (mlir::Type outputType : traceFunc.getFunctionType().getResults()) {
      outputTypes.push_back(outputType);
    }

    // Device type for trace input slots
    for (mlir::Type traceInputSlotType : traceInputSlotTypes) {
      outputTypes.push_back(traceInputSlotType);
    }

    // Device type for trace output slots
    for (mlir::Type outputType : traceFunc.getFunctionType().getResults()) {
      outputTypes.push_back(outputType);
    }

    // Create and insert function
    auto runAndCaptureTraceFuncType =
        builder.getFunctionType(inputTypes, outputTypes);

    TraceSmallString runAndCaptureTraceFuncName =
        getCaptureTraceFuncName(funcOp, traceFuncIndex);

    builder.setInsertionPoint(funcOp);
    auto runAndCaptureTraceFunc = builder.create<func::FuncOp>(
        funcOp.getLoc(), runAndCaptureTraceFuncName,
        runAndCaptureTraceFuncType);
    ttmlir::utils::setFunctionType(
        runAndCaptureTraceFunc,
        ttmlir::utils::FunctionType::TraceRunAndCapture);
    if (traceFunc.getAllArgAttrs()) {
      runAndCaptureTraceFunc.setAllArgAttrs(traceFunc.getAllArgAttrs());
    }
    runAndCaptureTraceFunc.setPrivate();

    // Build the body of the function
    auto *runAndCaptureTraceFuncEntryBlock =
        runAndCaptureTraceFunc.addEntryBlock();
    builder.setInsertionPointToStart(runAndCaptureTraceFuncEntryBlock);

    auto deviceOp =
        utils::getOrInsertDevice(rewriter, runAndCaptureTraceFuncEntryBlock);
    auto device = ttcore::lookupDevice(deviceOp);

    // Allocate trace input slots on device (using original device types).
    llvm::SmallVector<mlir::Value> traceInputSlots;
    for (size_t i = 0; i < runAndCaptureTraceFunc.getNumArguments(); i++) {
      // Constants/parameters are already on device and they are persisted trace
      // input slots, so we can just use the input arguments directly without
      // creating new slots.
      if (shouldKeepArgOnDevice(traceFunc, i)) {
        traceInputSlots.push_back(runAndCaptureTraceFunc.getArgument(i));
        continue;
      }

      // For input arguments, we need to create new trace input slots on device
      // and copy the data from host to device, hence, we are creating a new
      // device empty tensor for the trace input slot.
      mlir::Type traceInputSlotType = traceInputSlotTypes[i];

      RankedTensorType deviceTensorType =
          mlir::cast<RankedTensorType>(traceInputSlotType);

      ttnn::TTNNLayoutAttr ttnnLayoutAttr =
          mlir::cast<ttnn::TTNNLayoutAttr>(deviceTensorType.getEncoding());
      ttnn::MemoryConfigAttr memoryConfigAttr = ttnn::MemoryConfigAttr::get(
          context, ttnnLayoutAttr.getMemLayout(),
          ttnn::BufferTypeAttr::get(context, ttnnLayoutAttr.getBufferType()),
          utils::createShardSpecIfNeeded(ttnnLayoutAttr,
                                         device.getWorkerGrid()));

      auto emptyOp = builder.create<ttnn::EmptyOp>(
          runAndCaptureTraceFunc.getLoc(), deviceTensorType, deviceOp,
          ttnn::ShapeAttr::get(context, deviceTensorType.getShape()),
          ttcore::DataTypeAttr::get(context, ttnnLayoutAttr.getDataType()),
          ttnn::LayoutAttr::get(context, ttnnLayoutAttr.getLayout()),
          memoryConfigAttr);

      traceInputSlots.push_back(emptyOp.getResult());
    }

    // Copy inputs (already on host) directly into input trace device slots.
    for (size_t i = 0; i < traceInputSlots.size(); i++) {
      // Skip copy for constant/parameter arguments since they are already on
      // device and they are persisted trace input slots.
      if (shouldKeepArgOnDevice(traceFunc, i)) {
        continue;
      }

      // Input is on host (system memory), write it to input trace device slot.
      mlir::Value input = runAndCaptureTraceFunc.getArgument(i);

      builder.create<ttnn::WriteTensorOp>(runAndCaptureTraceFunc.getLoc(),
                                          input, traceInputSlots[i],
                                          /*blocking=*/false, /*cq_id=*/0);
    }

    // Call the trace function on the input slots.
    auto traceFuncCall = builder.create<func::CallOp>(
        runAndCaptureTraceFunc.getLoc(), traceFunc, traceInputSlots);

    // Start capturing the trace
    auto beginTraceCaptureOp = builder.create<ttnn::BeginTraceCaptureOp>(
        runAndCaptureTraceFunc.getLoc(), utils::getTraceIdType(context),
        deviceOp,
        /*cq_id=*/0);

    // Execute the trace on device and capture it.
    auto captureTraceCall = builder.create<func::CallOp>(
        runAndCaptureTraceFunc.getLoc(), traceFunc, traceInputSlots);

    // Complete the trace capture.
    builder.create<ttnn::EndTraceCaptureOp>(runAndCaptureTraceFunc.getLoc(),
                                            deviceOp, beginTraceCaptureOp,
                                            /*cq_id=*/0);

    // create the return op
    llvm::SmallVector<mlir::Value> returnValues;

    returnValues.push_back(beginTraceCaptureOp.getTraceId());
    for (mlir::Value output : traceFuncCall.getResults()) {
      returnValues.push_back(output);
    }
    for (mlir::Value inputSlot : traceInputSlots) {
      returnValues.push_back(inputSlot);
    }
    for (mlir::Value outputSlot : captureTraceCall.getResults()) {
      returnValues.push_back(outputSlot);
    }

    builder.create<func::ReturnOp>(runAndCaptureTraceFunc.getLoc(),
                                   returnValues);

    return mlir::success();
  }

  mlir::LogicalResult createExecuteTraceFunction(func::FuncOp funcOp,
                                                 uint64_t traceFuncIndex) {
    mlir::MLIRContext *context = &this->getContext();
    mlir::OpBuilder builder(context);
    mlir::IRRewriter rewriter(builder);

    TraceSmallString traceFuncName = getTraceFuncName(funcOp, traceFuncIndex);
    ModuleOp moduleOp = funcOp->getParentOfType<ModuleOp>();
    func::FuncOp traceFunc = moduleOp.lookupSymbol<func::FuncOp>(traceFuncName);
    if (!traceFunc) {
      return funcOp.emitError("Could not find trace function with name: " +
                              traceFuncName);
    }

    llvm::SmallVector<mlir::Type> inputTypes;
    inputTypes.push_back(utils::getTraceIdType(context));

    llvm::SmallVector<mlir::Type> outputTypes;

    // Create and insert function
    auto executeTraceFuncType =
        builder.getFunctionType(inputTypes, outputTypes);

    TraceSmallString executeTraceFuncName =
        getExecuteTraceFuncName(funcOp, traceFuncIndex);

    builder.setInsertionPoint(funcOp);
    auto executeTraceFunc = builder.create<func::FuncOp>(
        funcOp.getLoc(), executeTraceFuncName, executeTraceFuncType);
    ttmlir::utils::setFunctionType(executeTraceFunc,
                                   ttmlir::utils::FunctionType::TraceExecute);
    executeTraceFunc.setPrivate();

    // Build the body of the function
    auto *executeTraceFuncEntryBlock = executeTraceFunc.addEntryBlock();
    builder.setInsertionPointToStart(executeTraceFuncEntryBlock);

    auto deviceOp =
        utils::getOrInsertDevice(rewriter, executeTraceFuncEntryBlock);
    mlir::Value traceId = executeTraceFunc.getArgument(0);
    builder.create<ttnn::ExecuteTraceOp>(funcOp.getLoc(), deviceOp, traceId,
                                         /*cq_id=*/0, /*blocking=*/false);

    builder.create<func::ReturnOp>(funcOp.getLoc());

    return mlir::success();
  }

  mlir::LogicalResult mergeToLayoutOpsWithFuncArgs(func::FuncOp funcOp) {
    // Only process forward device functions
    auto funcType = ttmlir::utils::getFunctionType(funcOp);
    if (!funcType || *funcType != ttmlir::utils::FunctionType::ForwardDevice) {
      return mlir::success();
    }

    mlir::OpBuilder builder(&this->getContext());
    mlir::IRRewriter rewriter(builder);

    bool hasChanges = false;
    auto &entryBlock = funcOp.getBlocks().front();
    llvm::SmallVector<mlir::Type> newInputTypes;
    llvm::SmallVector<mlir::Operation *> opsToErase;
    llvm::SmallVector<std::pair<ttnn::MeshShardOp, mlir::Type>>
        meshShardsToUpdate;

    // Collect all function arguments and check if they have ToLayoutOp users.
    for (size_t argIdx = 0; argIdx < funcOp.getNumArguments(); argIdx++) {
      BlockArgument arg = funcOp.getArgument(argIdx);
      mlir::Type currentType = arg.getType();

      // First check for direct ToLayoutOp.
      ttnn::ToLayoutOp layoutOp = nullptr;
      ttnn::MeshShardOp meshShardOp = nullptr;

      // Check if argument has only one use.
      if (arg.hasOneUse()) {
        auto *user = *arg.getUsers().begin();

        // Check if it's a direct ToLayoutOp.
        if (auto directLayoutOp = mlir::dyn_cast<ttnn::ToLayoutOp>(user)) {
          layoutOp = directLayoutOp;
        }
        // Check if it's a MeshShardOp that leads to ToLayoutOp.
        else if (auto meshShard = mlir::dyn_cast<ttnn::MeshShardOp>(user)) {
          meshShardOp = meshShard;
          // Check if mesh_shard has a single use and it's a ToLayoutOp.
          if (meshShard.getResult().hasOneUse()) {
            auto *meshUser = *meshShard.getResult().getUsers().begin();
            if (auto toLayout = mlir::dyn_cast<ttnn::ToLayoutOp>(meshUser)) {
              layoutOp = toLayout;
            }
          }
        }
      }

      if (!layoutOp) {
        newInputTypes.push_back(currentType);
        continue;
      }

      // Get the target type from the ToLayoutOp.
      auto targetType = layoutOp.getResult().getType();

      if (meshShardOp) {
        // We need to update the function argument type and the mesh_shard
        // operation. The new input type should match the layout after
        // ToLayoutOp.
        auto tensorType = mlir::cast<RankedTensorType>(currentType);
        auto targetTensorType = mlir::cast<RankedTensorType>(targetType);

        // Create new type for function argument with the target layout
        // but keeping the original shape (before mesh_shard).
        auto newArgType = RankedTensorType::get(
            tensorType.getShape(), targetTensorType.getElementType(),
            targetTensorType.getEncoding());

        newInputTypes.push_back(newArgType);

        // Store mesh_shard to update its result type later
        meshShardsToUpdate.push_back({meshShardOp, targetType});

        // Replace ToLayoutOp uses with mesh_shard output
        layoutOp.getResult().replaceAllUsesWith(meshShardOp.getResult());
        opsToErase.push_back(layoutOp);
      } else {
        // Direct ToLayoutOp case (original logic)
        newInputTypes.push_back(targetType);

        // Replace all uses of ToLayoutOp with the function argument
        layoutOp.getResult().replaceAllUsesWith(arg);
        opsToErase.push_back(layoutOp);
      }

      hasChanges = true;
    }

    if (hasChanges) {
      // Update function signature
      auto funcType = funcOp.getFunctionType();
      auto newFuncType =
          builder.getFunctionType(newInputTypes, funcType.getResults());
      funcOp.setFunctionType(newFuncType);

      // Update block argument types
      for (size_t i = 0; i < newInputTypes.size(); i++) {
        entryBlock.getArgument(i).setType(newInputTypes[i]);
      }

      // Update mesh_shard operations' result types
      for (auto &[meshShardOp, newResultType] : meshShardsToUpdate) {
        meshShardOp.getResult().setType(
            mlir::cast<RankedTensorType>(newResultType));
      }

      // Erase the ToLayoutOps
      for (auto op : opsToErase) {
        rewriter.eraseOp(op);
      }
    }

    return mlir::success();
  }

  mlir::LogicalResult
  insertCaptureOrExecuteTraceOp(func::FuncOp funcOp,
                                llvm::ArrayRef<Operation *> opsToHoist,
                                uint64_t traceFuncIndex) {
    mlir::MLIRContext *context = &this->getContext();
    mlir::OpBuilder builder(context);
    mlir::IRRewriter rewriter(builder);

    TraceSmallString captureTraceFuncName =
        getCaptureTraceFuncName(funcOp, traceFuncIndex);
    ModuleOp moduleOp = funcOp->getParentOfType<ModuleOp>();
    func::FuncOp captureTraceFunc =
        moduleOp.lookupSymbol<func::FuncOp>(captureTraceFuncName);
    if (!captureTraceFunc) {
      return funcOp.emitError(
          "Could not find capture trace function with name: " +
          captureTraceFuncName);
    }

    TraceSmallString executeTraceFuncName =
        getExecuteTraceFuncName(funcOp, traceFuncIndex);
    func::FuncOp executeTraceFunc =
        moduleOp.lookupSymbol<func::FuncOp>(executeTraceFuncName);
    if (!executeTraceFunc) {
      return funcOp.emitError(
          "Could not find execute trace function with name: " +
          executeTraceFuncName);
    }

    llvm::SmallVector<mlir::Value> inputs;
    llvm::SmallVector<mlir::Value> outputs;
    llvm::SmallVector<mlir::Type> outputTypes;

    collectFunctionBoundary(opsToHoist, inputs, outputs);

    for (mlir::Value output : outputs) {
      outputTypes.push_back(output.getType());
    }

    auto captureTraceSymbolAttr =
        mlir::SymbolRefAttr::get(context, captureTraceFuncName);
    auto executeTraceSymbolAttr =
        mlir::SymbolRefAttr::get(context, executeTraceFuncName);

    Operation *firstOp = opsToHoist.front();

    builder.setInsertionPoint(firstOp);

    auto device = utils::getOrInsertDevice(rewriter, firstOp);

    // Convert inputs to match capture function signature
    llvm::SmallVector<mlir::Value> captureOrExecuteTraceOpInputs;

    for (size_t i = 0; i < inputs.size(); i++) {
      mlir::Value input = inputs[i];
      if (!mlir::isa<RankedTensorType>(input.getType())) {
        captureOrExecuteTraceOpInputs.push_back(input);
        continue;
      }

      // Check if this is a constant/parameter that should remain on device
      bool isConstant = false;
      if (mlir::isa<mlir::BlockArgument>(input)) {
        auto arg = mlir::cast<mlir::BlockArgument>(input);
        if (auto funcOp =
                mlir::dyn_cast<func::FuncOp>(arg.getOwner()->getParentOp())) {
          isConstant = shouldKeepArgOnDevice(funcOp, arg.getArgNumber());
        }
      } else if (auto result = mlir::dyn_cast<mlir::OpResult>(input)) {
        // Check if it's from a load_cached op (constant evaluation result)
        isConstant =
            mlir::isa<mlir::tt::ttcore::LoadCachedOp>(result.getDefiningOp());
      }

      RankedTensorType tensorType =
          mlir::cast<RankedTensorType>(input.getType());
      auto layout = mlir::cast<ttnn::TTNNLayoutAttr>(tensorType.getEncoding());

      // Constants must be on device, they can be captured directly without
      // needing to move them to system memory.
      if (isConstant) {
        assert(layout.getBufferType() == ttnn::BufferType::DRAM &&
               "Constant/parameter inputs must be on device.");
        captureOrExecuteTraceOpInputs.push_back(input);
      }
      // For inputs, convert them to system memory if needed
      else if (layout.getBufferType() != ttnn::BufferType::SystemMemory) {
        // Convert to system memory using ToLayoutOp
        RankedTensorType systemMemoryType =
            utils::RankedTensorTypeFactory::create(
                tensorType, ttnn::BufferType::SystemMemory);

        // Create memory config for system memory
        auto memoryConfigAttr = ttnn::MemoryConfigAttr::get(
            context, nullptr,
            ttnn::BufferTypeAttr::get(context, ttnn::BufferType::SystemMemory),
            /*shard_spec=*/nullptr);

        auto toLayoutOp = builder.create<ttnn::ToLayoutOp>(
            funcOp.getLoc(), systemMemoryType, input,
            /*layout=*/LayoutAttr::get(context, layout.getLayout()),
            /*dtype=*/ttcore::DataTypeAttr::get(context, layout.getDataType()),
            /*memory_config=*/memoryConfigAttr);
        captureOrExecuteTraceOpInputs.push_back(toLayoutOp.getResult());
      } else {
        // Already on system memory
        captureOrExecuteTraceOpInputs.push_back(input);
      }
    }

    auto traceOp = builder.create<ttnn::CaptureOrExecuteTraceOp>(
        funcOp.getLoc(), outputTypes, device, captureTraceSymbolAttr,
        executeTraceSymbolAttr, captureOrExecuteTraceOpInputs);

    // Replace uses of original outputs with the output of the trace op function
    for (size_t i = 0; i < outputs.size(); i++) {
      outputs[i].replaceAllUsesWith(traceOp->getResult(i));
    }

    // Remove the original ops in reverse order (to avoid dependency issues)
    for (auto it = opsToHoist.rbegin(); it != opsToHoist.rend(); it++) {
      rewriter.eraseOp(*it);
    }

    return mlir::success();
  }

  mlir::LogicalResult
  performHoistTransform(func::FuncOp funcOp,
                        llvm::ArrayRef<Operation *> opsToHoist) {
    uint64_t traceFuncIndex = getUniqueTraceFuncIndex();
    // Create trace function and trace op if there are ops to hoist
    ::mlir::LogicalResult result =
        createTraceFunction(funcOp, opsToHoist, traceFuncIndex);
    if (failed(result)) {
      return result;
    }

    result = createRunAndCaptureTraceFunction(funcOp, traceFuncIndex);
    if (failed(result)) {
      return result;
    }

    result = createExecuteTraceFunction(funcOp, traceFuncIndex);
    if (failed(result)) {
      return result;
    }

    result = insertCaptureOrExecuteTraceOp(funcOp, opsToHoist, traceFuncIndex);
    if (failed(result)) {
      return result;
    }

    return mlir::success();
  }

  mlir::LogicalResult processFuncOp(func::FuncOp funcOp) {
    // Skip non-forward functions.
    if (!ttmlir::utils::isForwardDeviceFunc(funcOp)) {
      return mlir::success();
    }

    if (funcOp.getBlocks().size() != 1) {
      return funcOp.emitError("FuncOp should have exactly one block");
    }

    llvm::SmallVector<Operation *> opsToHoist;

    mlir::Block &block = funcOp.getBlocks().front();

    // Collect all hoistable ops, but skip the first non-hoistable ops and the
    // last non-hoistable ops. Non-hoistable ops at the boundaries should remain
    // outside the trace
    bool startedCollecting = false;
    llvm::SmallVector<Operation *> allOps;
    for (mlir::Operation &op : block.getOperations()) {
      if (!::mlir::isa<func::ReturnOp>(op)) {
        allOps.push_back(&op);
      }
    }

    // Find the first hoistable op
    size_t firstHoistable = 0;
    for (size_t i = 0; i < allOps.size(); i++) {
      if (shouldHoistOp(allOps[i])) {
        firstHoistable = i;
        startedCollecting = true;
        break;
      }
    }

    // If we found hoistable ops, collect them until we hit non-hoistable ops at
    // the end
    if (startedCollecting) {
      // Find the last hoistable op (before any trailing non-hoistable ops)
      size_t lastHoistable = firstHoistable;
      for (size_t i = allOps.size() - 1; i > firstHoistable; i--) {
        if (shouldHoistOp(allOps[i])) {
          lastHoistable = i;
          break;
        }
      }

      // Collect all hoistable ops between first and last
      for (size_t i = firstHoistable; i <= lastHoistable; i++) {
        if (shouldHoistOp(allOps[i])) {
          opsToHoist.push_back(allOps[i]);
        } else {
          // We found a non-hoistable op in the middle - this is an error
          return allOps[i]->emitError(
              "Non-hoistable op found in the middle of hoistable ops");
        }
      }
    }

    if (opsToHoist.empty()) {
      return mlir::success();
    }

    // Perform the hoist transform
    mlir::LogicalResult result = performHoistTransform(funcOp, opsToHoist);
    if (failed(result)) {
      return result;
    }

    if (failed(mergeToLayoutOpsWithFuncArgs(funcOp))) {
      return result;
    }

    return mlir::success();
  }
};
} // namespace mlir::tt::ttnn
