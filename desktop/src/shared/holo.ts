import { useEffect, useState } from "react";

type Worker = {
  state: "disabled" | "unloaded" | "loading" | "ready" | "busy" | "unloading" | "failed";
  precision?: "nf4" | "bf16";
  completed?: number;
  points?: number;
  recovery_attempted?: boolean;
  last_failure?: {
    reason: string; stage: string; exit_code?: number | null; os_error?: number | null;
    dependency?: string; python?: string;
  } | null;
  stage?: string;
  reason?: string;
  active: boolean;
  connection_revision: number;
  allocated_mib?: number;
  reserved_mib?: number;
  total_mib?: number;
  load_ms?: number;
  last_ms?: number;
};

export const holoLabels = {
  disabled: "未配置", unloaded: "未加载", loading: "正在加载", ready: "已就绪",
  busy: "定位中", unloading: "正在释放显存", failed: "不可用",
};
export const holoStages: Record<string, string> = {
  restarting: "进程意外退出，正在自动重启一次", ready: "已加载待命", inference: "定位推理",
  starting: "启动独立进程", libraries: "准备推理环境", torch: "导入 PyTorch",
  transformers: "导入 Transformers 和图像处理器", qwen: "导入 Qwen3.5 模型",
  cuda: "检查 CUDA 和 BF16 支持", processor: "读取图像处理器", quantization: "配置 NF4 量化",
  weights: "加载模型权重", finalizing: "检查 GPU 并初始化",
};
export const holoReasons: Record<string, string> = {
  idle: "空闲后已释放。下次需要定位时会在后台加载。",
  on_demand: "首次需要定位时在后台加载，也可以提前加载。",
  manual: "已暂停自动加载。点击加载即可继续使用。",
  cuda: "需要支持 BF16 的 CUDA 显卡。", checkpoint: "请检查模型目录、权重和量化选项。",
  dependencies: "依赖导入失败。请核对桌面客户端所用 Python 环境中的依赖版本。",
  missing_dependency: "缺少依赖。请核对桌面客户端使用的 Python 解释器及其已安装的包。",
  out_of_memory: "显存不足。请释放显存或选择 NF4，再重试。",
  system_memory: "系统内存或虚拟内存不足。请先释放内存，再重新加载。",
  dll: "无法加载运行库。请检查客户端 Python 环境中的 PyTorch、CUDA 和 bitsandbytes。",
  permission: "启动进程或读取模型时被拒绝，请检查 Python 和模型目录的访问权限。",
  nf4_options: "NF4 需要已合并权重，请关闭独立适配器、嵌入卸载和预填充图。",
  spawn: "无法启动子进程，请检查客户端 Python 环境。",
  protocol: "定位进程返回了无效结果，已丢弃。",
  timeout: "定位进程超时，已停止。", process: "定位进程已退出。", model: "模型加载或推理失败。",
};

export function useHoloWorker(http: string | undefined, paused = false) {
  const [worker, setWorker] = useState<Worker | null>(null);
  useEffect(() => {
    if (!http) {
      setWorker(null);
      return;
    }
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      if (!document.hidden) {
        try {
          const response = await fetch(http + "/api/holo", { signal: controller.signal, cache: "no-store" });
          if (!response.ok) throw new Error();
          const data = await response.json() as Worker;
          if (!controller.signal.aborted) setWorker(data);
        } catch {
          if (!controller.signal.aborted) setWorker(null);
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 1500);
    }
    if (!paused) void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [http, paused]);
  return [worker, setWorker] as const;
}

export function holoSummary(worker: Worker) {
  if (worker.state === "loading") return worker.stage === "restarting" || worker.recovery_attempted ? "重启中" : "加载中";
  if (worker.state === "ready" && worker.completed) return "定位 " + worker.completed + " 次";
  return holoLabels[worker.state];
}

export function holoFailure(worker: Worker) {
  const problem = worker.last_failure;
  if (!problem) return holoReasons[worker.reason || ""];
  const parts = [
    holoStages[problem.stage],
    problem.python && "Python " + problem.python,
    problem.dependency,
    problem.os_error != null && "系统错误 " + problem.os_error,
    problem.exit_code != null && "退出码 " + problem.exit_code,
  ].filter(Boolean);
  const advice = problem.reason === "dependencies" && problem.stage === "qwen"
    ? "请检查 Transformers 是否支持 Qwen3_5ForConditionalGeneration，以及相关依赖是否兼容。"
    : holoReasons[problem.reason];
  return [parts.join(" · "), advice].filter(Boolean).join("。");
}
