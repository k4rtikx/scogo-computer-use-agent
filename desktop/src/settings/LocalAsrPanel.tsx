import { useEffect, useState } from "react";
import { localAsrError } from "../shared/connection";
import type { ClientSettings, LocalAsrStatus } from "../shared/types";

const labels: Record<LocalAsrStatus["state"], string> = {
  disabled: "已停用", starting: "正在检查本机服务", loading: "正在加载语音模型", downloading: "正在下载语音模型",
  ready: "已就绪", external: "已连接已有服务", failed: "不可用", stopping: "正在关闭",
};

type Status = LocalAsrStatus & { connection_revision?: number };

export function LocalAsrPanel({ http, saved, onDownload }: {
  http: string; saved: ClientSettings; onDownload: () => void;
}) {
  const [status, setStatus] = useState<Status | undefined>(saved.local_asr);
  const [requesting, setRequesting] = useState(false);
  const [error, setError] = useState("");
  const url = http + "/api/audio/stream/local";
  const active = saved.local_asr?.enabled;
  useEffect(() => {
    if (!active || requesting) return;
    const controller = new AbortController();
    let timer: ReturnType<typeof setTimeout>;
    async function poll() {
      if (!document.hidden) {
        try {
          const response = await fetch(url, { signal: controller.signal, cache: "no-store" });
          if (!response.ok) throw new Error();
          const data: Status = await response.json();
          if (!controller.signal.aborted) setStatus(data);
        } catch {
          if (!controller.signal.aborted) setStatus(undefined);
        }
      }
      if (!controller.signal.aborted) timer = setTimeout(poll, 1500);
    }
    void poll();
    return () => { controller.abort(); clearTimeout(timer); };
  }, [url, active, requesting]);

  async function download() {
    setRequesting(true);
    onDownload();
    setError("");
    try {
      const response = await fetch(url, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action: "download", connection_revision: saved.connection_revision }),
      });
      if (!response.ok) throw new Error();
      setStatus(await response.json());
    } catch {
      setError("无法开始下载，请检查已保存的配置并重新测试。");
    } finally {
      setRequesting(false);
    }
  }

  if (!saved.local_asr) return <p>当前客户端服务不支持自动启动，请更新后重启。</p>;
  if (!active) return <p>保存后自动启动本机 SenseVoice 和 Silero VAD（CPU），此后随客户端启动。测试时可临时启动，不打开麦克风。</p>;
  if (!status) return <p className="error">暂时无法读取本机 ASR 状态。</p>;
  if (status.connection_revision != null && status.connection_revision !== saved.connection_revision) {
    return <p>连接已更改，请重新打开设置。</p>;
  }
  const running = status.state === "ready" || status.state === "external";
  const failed = status.state === "failed";
  const missing = failed && ["models", "download"].includes(status.reason);
  return (
    <div className="asr-status">
      <strong role="status" className={running ? "ok" : failed ? "error" : ""}>
        本机 ASR · {labels[status.state]}
      </strong>
      {status.state === "external" ? <p>沿用已启动的流式识别服务，退出客户端时保持运行。</p> :
        <p>SenseVoice + Silero VAD · CPU · 随客户端启动和退出。开启麦克风后才开始识别。</p>}
      {["starting", "loading", "downloading"].includes(status.state) && <progress aria-label="准备本机 ASR" />}
      {failed && status.reason !== "models" && <p>{localAsrError(status.reason)}</p>}
      {missing && <>
        <p>需要从 Hugging Face 和 GitHub 下载语音模型。下载只使用模型文件，不发送音频。</p>
        <button type="button" className="btn" disabled={requesting} onClick={download}>下载模型并启动</button>
        {error && <p className="error">{error}</p>}
      </>}
    </div>
  );
}
