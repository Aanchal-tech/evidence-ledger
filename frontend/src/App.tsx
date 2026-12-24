import { useCallback, useEffect, useMemo, useState } from "react";
import { Activity, ArrowDownLeft, ArrowUpRight, Check, ChevronRight, CircleAlert, FileText, Fingerprint, Landmark, LogOut, RefreshCw, Search, ShieldCheck, Sparkles, UserRound, X } from "lucide-react";

const API = import.meta.env.VITE_API_URL ?? "http://127.0.0.1:8000";
type CaseRow = {
  application_id: string; status: string; application: Record<string, unknown>;
  recommendation: { decision: string; flags: string[]; reasons: string[]; metrics?: Record<string, number> | null };
  final_decision?: string | null;
};
type Evidence = { field_path: string; value: unknown; source_file: string; page_number: number | null; snippet: string | null; match_type: string };
type Document = { doc_type: string; filename: string; sha256: string; size_bytes: number; extraction?: { ok: boolean; attempts: number; error?: string | null }; field_sources: Evidence[] };
type CaseDetail = CaseRow & { facts: Record<string, unknown>; documents: Document[]; agent_outputs: { agent: string; summary: string }[]; audit_log: { event: string; actor: string; reason?: string | null; created_at: string }[] };

async function request<T>(path: string, key: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(`${API}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", "X-Review-Key": key, ...(init.headers ?? {}) },
  });
  const body = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(body.detail ?? `${response.status} ${response.statusText}`);
  return body as T;
}

function pretty(value: unknown) {
  if (value === null || value === undefined) return "—";
  if (typeof value === "object") return JSON.stringify(value);
  return String(value);
}

function App() {
  const [keyInput, setKeyInput] = useState(() => localStorage.getItem("loan-review-key") ?? "");
  const [key, setKey] = useState("");
  const [cases, setCases] = useState<CaseRow[]>([]);
  const [selected, setSelected] = useState<CaseDetail | null>(null);
  const [search, setSearch] = useState("");
  const [reviewer, setReviewer] = useState("");
  const [reason, setReason] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [notice, setNotice] = useState("");

  const refreshQueue = useCallback(async (activeKey: string) => {
    const rows = await request<CaseRow[]>("/cases", activeKey);
    setCases(rows);
    return rows;
  }, []);

  const loadDetail = useCallback(async (id: string, activeKey: string) => {
    setSelected(await request<CaseDetail>(`/cases/${id}`, activeKey));
  }, []);

  const connect = async () => {
    setBusy(true); setError(""); setNotice("");
    try {
      const rows = await refreshQueue(keyInput);
      localStorage.setItem("loan-review-key", keyInput);
      setKey(keyInput);
      if (rows[0]) await loadDetail(rows[0].application_id, keyInput);
    } catch (e) { setError(e instanceof Error ? e.message : "Could not connect to the review API"); }
    finally { setBusy(false); }
  };

  useEffect(() => {
    if (!key) return;
    const timer = window.setInterval(() => { void refreshQueue(key).catch(() => undefined); }, 15000);
    return () => window.clearInterval(timer);
  }, [key, refreshQueue]);

  const visible = useMemo(() => cases.filter((item) => {
    const needle = search.trim().toLowerCase();
    return !needle || item.application_id.toLowerCase().includes(needle)
      || String(item.application.full_name ?? "").toLowerCase().includes(needle);
  }), [cases, search]);

  const review = async (decision: "APPROVE" | "REJECT") => {
    if (!selected) return;
    setBusy(true); setError(""); setNotice("");
    try {
      await request(`/cases/${selected.application_id}/review`, key, {
        method: "POST", body: JSON.stringify({ decision, reason, reviewer }),
      });
      setNotice(`${selected.application_id} marked ${decision === "APPROVE" ? "approved" : "rejected"}.`);
      setReason("");
      await refreshQueue(key);
      await loadDetail(selected.application_id, key);
    } catch (e) { setError(e instanceof Error ? e.message : "Review could not be saved"); }
    finally { setBusy(false); }
  };

  const disconnect = () => {
    setKey(""); setKeyInput(""); setCases([]); setSelected(null);
    localStorage.removeItem("loan-review-key"); setError(""); setNotice("");
  };

  return <div className="app-shell">
    <aside className="sidebar">
      <div className="brand"><div className="brand-mark"><Landmark size={19} strokeWidth={2.3} /></div><div><strong>Northstar</strong><small>UNDERWRITING DESK</small></div></div>
      <div className="nav-label">WORKSPACE</div>
      <button className="nav-item active"><span className="nav-icon"><FileText size={17} /></span>Review queue<span className="nav-count">{cases.filter((c) => c.status === "PENDING_REVIEW").length}</span></button>
      <div className="side-note"><div className="side-note-icon"><ShieldCheck size={17} /></div><div><strong>Human review required</strong><p>Policy results are recommendations. A reviewer makes the final call.</p></div></div>
      <div className="sidebar-bottom"><div className="connection"><span className={key ? "status-dot online" : "status-dot"} />{key ? "API connected" : "API not connected"}</div>{key && <button className="text-button" onClick={disconnect}><LogOut size={15} /> Disconnect</button>}</div>
    </aside>

    <main className="main-area">
      <header className="topbar"><div className="breadcrumbs">Loan operations <ChevronRight size={14} /> <strong>Case review</strong></div><div className="topbar-right"><span className="env-pill"><span />SYNTHETIC DATA</span><div className="avatar">RV</div></div></header>
      {!key ? <section className="connect-screen"><div className="connect-card"><div className="connect-icon"><Fingerprint size={23} /></div><div className="eyebrow">REVIEW ACCESS</div><h1>Connect to your review queue</h1><p>Enter the local review key configured with <code>LOANUW_REVIEW_API_KEY</code>.</p><label htmlFor="review-key">Review API key</label><input id="review-key" type="password" value={keyInput} onChange={(e) => setKeyInput(e.target.value)} onKeyDown={(e) => e.key === "Enter" && void connect()} placeholder="Your local review key" /><button className="primary-button full" onClick={() => void connect()} disabled={busy || !keyInput}>{busy ? "Connecting…" : "Connect to queue"}<ArrowUpRight size={16} /></button>{error && <div className="error-box"><CircleAlert size={16} />{error}</div>}<div className="connect-foot"><ShieldCheck size={15} /> The key is kept in this browser only.</div></div></section> : <>
        <section className="page-heading"><div><div className="eyebrow">OPERATIONS / REVIEW</div><h1>Case review</h1><p>Review extracted evidence, understand the policy recommendation, and record a decision.</p></div><button className="icon-button" title="Refresh queue" onClick={() => void refreshQueue(key).catch((e) => setError(String(e)))}><RefreshCw size={17} /></button></section>
        {error && <div className="toast error-box"><CircleAlert size={16} />{error}<button onClick={() => setError("")}><X size={15} /></button></div>}
        {notice && <div className="toast success-box"><Check size={16} />{notice}<button onClick={() => setNotice("")}><X size={15} /></button></div>}
        <div className="workspace-grid">
          <section className="queue-panel panel"><div className="panel-heading"><div><div className="eyebrow">INBOX</div><h2>Applications <span className="count-badge">{visible.length}</span></h2></div><button className="mini-icon" onClick={() => void refreshQueue(key).catch((e) => setError(String(e)))}><RefreshCw size={15} /></button></div><div className="search-wrap"><Search size={15} /><input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search applicant or case ID" /></div><div className="queue-list">{visible.map((item) => <button key={item.application_id} onClick={() => void loadDetail(item.application_id, key).catch((e) => setError(String(e)))} className={`case-row ${selected?.application_id === item.application_id ? "selected" : ""}`}><div className="case-row-top"><span className="case-id">{item.application_id}</span><span className={`status-tag ${item.status.toLowerCase()}`}>{item.status.replaceAll("_", " ")}</span></div><strong>{pretty(item.application.full_name)}</strong><div className="case-row-bottom"><span>{pretty(item.application.purpose)}</span><span className={`decision-mini ${item.recommendation.decision.toLowerCase()}`}>{item.recommendation.decision.replaceAll("_", " ")}</span></div></button>)}{visible.length === 0 && <div className="empty-list"><FileText size={23} /><strong>No cases found</strong><span>Process a case with DATABASE_URL set to add it here.</span></div>}</div><div className="queue-footer"><span className="live-dot" />Queue refreshes every 15 seconds</div></section>

          {selected ? <section className="detail-column"><div className="detail-header"><div><div className="case-title-line"><span className="eyebrow">APPLICATION</span><span className={`status-tag ${selected.status.toLowerCase()}`}>{selected.status.replaceAll("_", " ")}</span></div><h2>{pretty(selected.application.full_name)}</h2><p>{selected.application_id} <span className="dot-sep">·</span> {pretty(selected.application.purpose)} <span className="dot-sep">·</span> Applied {pretty(selected.application.application_date)}</p></div></div>
            <div className="summary-grid"><div className="summary-card"><div className="summary-label"><Activity size={15} /> POLICY RECOMMENDATION</div><div className={`recommendation ${selected.recommendation.decision.toLowerCase()}`}>{selected.recommendation.decision.replaceAll("_", " ")}</div><div className="summary-sub">Deterministic rules result</div></div><div className="summary-card metric-card"><div className="summary-label"><Landmark size={15} /> UNDERWRITING SNAPSHOT</div><div className="metrics"><div><small>Credit score</small><strong>{selected.recommendation.metrics?.credit_score ?? "—"}</strong></div><div><small>Monthly income</small><strong>{selected.recommendation.metrics?.gross_monthly_income != null ? `$${selected.recommendation.metrics.gross_monthly_income.toLocaleString()}` : "—"}</strong></div><div><small>Debt-to-income</small><strong>{selected.recommendation.metrics?.dti != null ? `${(selected.recommendation.metrics.dti * 100).toFixed(1)}%` : "—"}</strong></div></div></div></div>
            {selected.recommendation.flags?.length > 0 && <div className="flags-strip"><div className="summary-label"><CircleAlert size={15} /> VERIFICATION FLAGS</div><div className="flag-list">{selected.recommendation.flags.map((flag) => <span className="flag-chip" key={flag}>{flag.replaceAll("_", " ")}</span>)}</div></div>}
            <section className="evidence-section"><div className="section-heading"><div><div className="eyebrow">DOCUMENT REVIEW</div><h3>Extracted evidence</h3></div><span className="evidence-note"><Sparkles size={14} /> Values linked to PDF text</span></div>{selected.documents.map((doc) => <article className="document-card" key={doc.doc_type}><div className="document-heading"><div className="document-type-icon"><FileText size={17} /></div><div className="document-title"><strong>{doc.doc_type.replaceAll("_", " ")}</strong><span>{doc.filename} <span className="dot-sep">·</span> {(doc.size_bytes / 1024).toFixed(0)} KB</span></div><span className={`extract-pill ${doc.extraction?.ok ? "good" : "bad"}`}>{doc.extraction?.ok ? "EXTRACTED" : "CHECK"}</span></div><div className="evidence-table"><div className="evidence-head"><span>FIELD / VALUE</span><span>SOURCE EVIDENCE</span></div>{doc.field_sources.map((item) => <div className="evidence-row" key={`${doc.doc_type}-${item.field_path}`}><div className="field-cell"><span className="field-path">{item.field_path}</span><strong>{pretty(item.value)}</strong></div><div className="source-cell">{item.match_type === "NOT_FOUND" ? <><span className="source-meta"><FileText size={13} /> {item.source_file} <i>·</i> source text not matched</span><span className="source-snippet missing">No exact text match found in this PDF.</span></> : <><span className="source-meta"><FileText size={13} /> {item.source_file} <i>·</i> Page {item.page_number} <span className="match-indicator">{item.match_type === "EXACT_NUMBER_MATCH" ? "NUMBER MATCH" : "TEXT MATCH"}</span></span><span className="source-snippet">{item.snippet}</span></>}</div></div>)}{doc.field_sources.length === 0 && <div className="doc-empty">No extracted fields were saved for this document.</div>}</div></article>)}{selected.documents.length === 0 && <div className="empty-list"><FileText size={22} /><strong>No uploaded documents</strong></div>}</section>
            {selected.status === "PENDING_REVIEW" ? <section className="review-panel panel"><div className="review-intro"><div className="review-icon"><UserRound size={18} /></div><div><div className="eyebrow">HUMAN DECISION</div><h3>Complete your review</h3><p>Your decision is recorded separately from the policy recommendation.</p></div></div><div className="review-fields"><label>Reviewer<input value={reviewer} onChange={(e) => setReviewer(e.target.value)} placeholder="Your name or work email" /></label><label>Reason<textarea value={reason} onChange={(e) => setReason(e.target.value)} placeholder="Summarize the evidence behind your decision…" rows={3} /></label></div><div className="review-actions"><span>Reason required for either decision</span><div><button className="reject-button" disabled={busy || !reviewer.trim() || !reason.trim()} onClick={() => void review("REJECT")}><X size={15} /> Reject</button><button className="approve-button" disabled={busy || !reviewer.trim() || !reason.trim()} onClick={() => void review("APPROVE")}><Check size={15} /> Approve</button></div></div></section> : <section className="finalized-banner"><ShieldCheck size={18} /><div><strong>Human review complete</strong><span>{selected.final_decision} · {selected.audit_log.find((e) => e.event === "HUMAN_REVIEW_COMPLETED")?.reason ?? selected.audit_log.at(-1)?.reason}</span></div></section>}
            {selected.agent_outputs.length > 0 && <details className="agent-trace"><summary><Sparkles size={15} /> Agent run trace <ChevronRight size={15} /></summary><div>{selected.agent_outputs.map((agent, index) => <p key={`${agent.agent}-${index}`}><strong>{agent.agent}</strong>{agent.summary}</p>)}</div></details>}
          </section> : <section className="detail-empty panel"><ArrowDownLeft size={22} /><strong>Select a case to review</strong><span>Choose an application from the queue.</span></section>}
        </div>
        <footer className="page-footer"><span>LOAN UNDERWRITING REVIEW</span><span>Source matches are text evidence, not PDF coordinate highlights.</span></footer>
      </>}
    </main>
  </div>;
}

export default App;
