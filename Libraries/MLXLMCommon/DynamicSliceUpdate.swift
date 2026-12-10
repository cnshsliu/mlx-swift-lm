import Cmlx
import Foundation
import MLX

/// `mlx_slice_update_dynamic`: write `update` into `src` at a start index that
/// stays a graph input. The integer `slice_update` bakes the start at trace
/// time, so a compiled decode step cannot move its KV write as the cache grows.
public func sliceUpdateDynamic(
    _ src: MLXArray, update: MLXArray, start: MLXArray, axes: [Int32],
    stream: StreamOrDevice = .default
) -> MLXArray {
    var result = mlx_array_new()
    axes.withUnsafeBufferPointer { axesPtr in
        _ = mlx_slice_update_dynamic(
            &result,
            src.ctx,
            update.ctx,
            start.ctx,
            axesPtr.baseAddress,
            axes.count,
            stream.ctx)
    }
    return MLXArray(result)
}
