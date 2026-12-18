import { useState } from "react";
import { holoFailure, holoLabels, holoReasons, holoStages, useHoloWorker } from "../shared/holo";
import { Toggle, type Editor } from "./ConnectionForm";

type Command = "load" | "restart" | "unload";

function HoloStatus({ http, revision, dirty, manual }: { http: string; revision?: number; dirty: boolean; manual: boolean }) {
  const [command, setCommand] = useState<Command | null>(null);
  const [worker, setWorker] = useHoloWorker(http, !!command);
  const [error, setError] = useState("");

  async function run(action: Command) {
    setCommand(action);
    setError("");
    try {
      const response = await fetch(http + "/api/holo", {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ action, connection_revision: revision }),
      });
      if (!response.ok) throw new Error(response.status === 409 ? "请停止任务并重新打开设置。" : "操作失败，请检查本机服务。");
      setWorker(await response.json());
    } catch (err) {
      setError(err instanceof Error ? err.message : "无法连接本机服务。");
    } finally {
      setCommand(null);
    }
  }

  if (!worker) return <p>正在连接本机定位服务…</p>;
  if (worker.connection_revision !== revision) return <p>连接已更改，请重新打开设置。</p>;
  const state = worker.state;
  const note = manual && worker.reason === "idle" ? "空闲后已释放。点击加载即可继续使用。" :
    state === "failed" ? holoFailure(worker) : holoStages[worker.stage || ""] || holoReasons[worker.reason || ""];
  const stopped = state === "unloaded" || state === "failed";
  return (
    <div className="holo-status">
      <div className="row">
        <strong className={state === "ready" ? "ok" : state === "failed" ? "error" : ""} role="status">
          {holoLabels[state]}{worker.precision && " · " + worker.precision.toUpperCase()}
        </strong>
        {worker.load_ms != null && <small>加载 {(worker.load_ms / 1000).toFixed(1)} 秒</small>}
        {worker.last_ms != null && <small>上次 {worker.last_ms} ms</small>}
      </div>
      {note && <p>{note}</p>}
      {worker.recovery_attempted && <small>{state === "ready" || state === "busy" ? "已从异常退出中恢复。" :
        state === "failed" ? "自动重启后仍然失败，已停止重试。" : "正在尝试恢复进程。"}</small>}
      {(state === "ready" || state === "busy") && worker.completed != null &&
        <small>{worker.completed ? `本进程已完成 ${worker.completed} 次定位，返回 ${worker.points || 0} 个候选点。` :
          "模型已加载，尚未完成定位。键盘操作和已绑定的控件无需调用 Holo。"}</small>}
      {state === "loading" && <progress aria-label="加载 Holo" />}
      {worker.allocated_mib != null && worker.total_mib != null && <>
        <progress aria-label="模型显存占比" max={worker.total_mib} value={worker.allocated_mib} />
        <small>模型分配 {worker.allocated_mib} MiB · 预留 {worker.reserved_mib} MiB · 显卡容量 {worker.total_mib} MiB</small>
      </>}
      {dirty ? <p>保存或撤销更改后可管理进程。</p> : worker.active ? <p>请先停止任务再管理进程。</p> :
        state !== "disabled" && state !== "unloading" && (
          <div className="test">
            <button type="button" className="btn" disabled={!!command} onClick={() => run(stopped ? "load" : "restart")}>
              {stopped ? "加载" : "重启"}
            </button>
            {!stopped && <button type="button" className="btn subtle" disabled={!!command} onClick={() => run("unload")}>
              {state === "loading" ? "停止加载" : "卸载并释放显存"}
            </button>}
          </div>
        )}
      {error && <p className="error" role="alert">{error}</p>}
    </div>
  );
}

export function HoloPanel({ saved, draft: d, update, http, dirty }: Editor & { http: string; dirty: boolean }) {
  const local = saved.grounder_base_url?.replace(/\/+$/, "") === "local://holo";
  return (
    <section>
      <div className="row">
        <h3>本机精定位</h3>
        <Toggle label="Holo" checked={d.holoEnabled} change={holoEnabled => update({ holoEnabled })} />
      </div>
      {d.holoEnabled && <>
        {local && saved.grounder_model && <HoloStatus http={http} revision={saved.connection_revision} dirty={dirty}
          manual={saved.holo_load === "manual"} />}
        <p>在独立进程中运行。未就绪时继续使用主模型和已启用的本地检查。{d.output === "flash" && d.profile === null &&
          "Flash 电脑操作仅在模型请求精定位时调用 Holo。"}</p>
        {!local && saved.grounder_base_url && <p className="error">保存后会替换现有定位服务并清除其密钥。</p>}
        <details open={!local}>
          <summary>模型与显存 · {d.holoPrecision !== "auto" ? d.holoPrecision.toUpperCase() :
            saved.holo_precision !== "auto" ? "沿用启动环境" : saved.holo_nf4 ? "NF4" : "BF16"}</summary>
          <div className="stack">
            <label className="field">
              本地模型目录
              <input spellCheck={false} value={d.holoPath} onChange={e => update({ holoPath: e.target.value })}
                placeholder="包含 config.json 的目录" />
            </label>
            <label className="field">
              权重精度
              <select value={d.holoPrecision} onChange={e => update({ holoPrecision: e.target.value as typeof d.holoPrecision })}>
                <option value="auto">沿用启动环境</option>
                <option value="nf4">NF4 · 4 bit</option>
                <option value="bf16">BF16 · 16 bit</option>
              </select>
              <small>NF4 需要独立的已合并权重和 bitsandbytes。</small>
            </label>
            <label className="field">
              加载方式
              <select value={d.holoLoad} onChange={e => update({ holoLoad: e.target.value as typeof d.holoLoad })}>
                <option value="auto">自动 · NF4 随启动，BF16 按需</option>
                <option value="startup">随客户端后台加载</option>
                <option value="on_demand">需要定位时后台加载</option>
                <option value="manual">仅手动加载</option>
              </select>
            </label>
            <label className="field">
              空闲释放显存（分钟）
              <input type="number" min="0" max="1440" step="1" value={d.holoIdle}
                onChange={e => update({ holoIdle: e.target.value })} />
              <small>填 0 保持常驻。主动卸载后本次运行暂停自动加载。</small>
            </label>
            <Toggle label="围绕候选位置裁剪" checked={d.holoZoom} change={holoZoom => update({ holoZoom })} />
          </div>
        </details>
      </>}
    </section>
  );
}
