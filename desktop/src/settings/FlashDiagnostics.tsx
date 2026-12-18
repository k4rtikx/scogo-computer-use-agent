import { useEffect, useState } from "react";

type Turn = {
  step: number; turn_ms: number; view: string; model_frame?: [number, number]; reported_model?: string;
  thinking?: "off" | "low"; requests?: number; action?: string; safety?: string; rejection?: string;
  targeting?: string; binding?: string; visible_controls?: number; hints_timeout?: boolean;
  refine_requested?: boolean; refinement?: string; holo_state?: string; effect?: string; receipt_ok?: boolean;
  input_attempted: boolean; outcome: string;
  capture_ms?: number; uia_ms?: number; encode_ms?: number; hints_ms?: number; model_ms?: number;
  first_content_ms?: number; refinement_ms?: number; safety_ms?: number; confirmation_ms?: number;
  execute_ms?: number; settle_ms?: number;
};

const views: Record<string, string> = { screen: "整屏", window: "窗口", region: "局部" };
const effects: Record<string, string> = {
  toggled: "已核对开关变化", selected: "已核对选中状态", changed: "画面有变化",
  unchanged: "未检测到画面变化", unknown: "效果待核对",
  control_unchanged: "目标控件状态未变",
};

function outcome(t: Turn) {
  if (t.input_attempted && !t.receipt_ok) return "输入结果不确定";
  if (t.rejection) return "已拦截 · " + t.rejection;
  if (t.safety === "block") return "安全检查拦截";
  if (t.effect) return effects[t.effect];
  if (t.input_attempted) return "已发送输入";
  return t.outcome === "done" ? "本轮结束" : "未发送输入";
}

function timing(t: Turn) {
  const items: [string, number | undefined][] = [
    ["截图", t.capture_ms], ["控件", t.uia_ms], ["编码", t.encode_ms], ["摘要", t.hints_ms],
    ["模型", t.model_ms], ["首段正文", t.first_content_ms], ["精定位", t.refinement_ms],
    ["安全检查", t.safety_ms], ["等待确认", t.confirmation_ms], ["执行", t.execute_ms], ["观察结果", t.settle_ms],
  ];
  return items.flatMap(([name, ms]) => ms == null ? [] : [name + " " + Math.round(ms)]).join(" · ");
}

/** Read only when opened. The daemon retains the last eight summaries for this task. */
export function FlashDiagnostics({ http, revision }: { http: string; revision?: number }) {
  const [open, setOpen] = useState(false);
  const [turns, setTurns] = useState<Turn[]>([]);
  const [error, setError] = useState("");
  const [refresh, setRefresh] = useState(0);
  useEffect(() => {
    if (!open) return;
    const controller = new AbortController();
    const reload = () => setRefresh(n => n + 1);
    window.addEventListener("focus", reload);
    async function load() {
      try {
        const res = await fetch(http + "/api/status", { signal: controller.signal, cache: "no-store" });
        if (!res.ok) throw new Error();
        const data = await res.json();
        if (controller.signal.aborted) return;
        setError(data.settings.connection_revision === revision ? "" : "连接已更改，请重新打开设置。");
        setTurns(data.status.flash_turns || []);
      } catch {
        if (!controller.signal.aborted) setError("无法读取本机诊断。");
      }
    }
    void load();
    return () => { controller.abort(); window.removeEventListener("focus", reload); };
  }, [http, revision, open, refresh]);

  return (
    <details onToggle={e => setOpen(e.currentTarget.open)}>
      <summary>最近的 Flash 请求 · 本机诊断</summary>
      <div className="stack flash-log">
        <div className="row">
          <small>最近一次任务，最多 8 轮。耗时单位为 ms，部分步骤并行。</small>
          <button type="button" className="btn subtle" onClick={() => setRefresh(n => n + 1)}>刷新</button>
        </div>
        {error ? <p className="error">{error}</p> : !turns.length ? <p>暂无 Flash 请求。命中本地快捷指令时无需请求模型。</p> :
          turns.slice().reverse().map((t, i) => (
            <div className="flash-step" key={i}>
              <div className="row">
                <strong>第 {t.step} 步 · {t.action || "未取得动作"}</strong>
                <span>{Math.round(t.turn_ms)} ms</span>
              </div>
              <p>{outcome(t)}</p>
              <small>{[views[t.view], t.model_frame?.join(" × "), t.thinking === "low" ? "轻量思考" : "关闭思考",
                t.hints_timeout ? "摘要超时" : t.visible_controls ? t.visible_controls + " 个控件" : "",
                t.binding === "number" ? "按编号定位" : t.binding === "control" ? "本机控件匹配" : t.targeting === "point" ? "视觉坐标" : "",
                t.refine_requested && (t.binding ? "已跳过精定位" : t.refinement === "unchanged" ? "保留原坐标" : t.refinement && "已精定位"),
                t.holo_state && "Holo " + t.holo_state].filter(Boolean).join(" · ")}</small>
              <small>{timing(t)}</small>
              {t.reported_model && <small>服务返回 {t.reported_model} · {t.requests} 次请求</small>}
            </div>
          ))}
      </div>
    </details>
  );
}
