"""utils：通用工具。

性能指标：
Capture FPS      = capture_count / 墙钟总时长
Sampling FPS     = sample_count / 墙钟总时长
Inference Latency 均值 = inference_latency_sum / inference_count
Queue Wait 均值  = queue_wait_sum / inference_count     ← 入队到出队时延 只统计成功推理的帧
E2E Latency 均值 = e2e_latency_sum / inference_count     ← 端到端时延 只统计成功推理的帧
Dropped Frames   = frames_queue.dropped                 ← 已有，只统计入队后被丢的
GPU Memory       = torch.cuda.memory_allocated() / max_memory_allocated()  ← summary() 时查

"""
