"use client";
import React, { useEffect, useState } from "react";

type Control = { user_hash: string; is_blocked: boolean; daily_token_quota: number | null };
type User = { user_hash: string; total_runs: number; total_tokens: number };
type Audit = { id: number; admin_email: string; action: string; target_hash: string | null; created_at: string };

export function AdminUserControls() {
  const [controls, setControls] = useState<Record<string, Control>>({});
  const [users, setUsers] = useState<User[]>([]);
  const [audit, setAudit] = useState<Audit[]>([]);
  const [search, setSearch] = useState("");
  const [notice, setNotice] = useState("");
  const [tab, setTab] = useState<"users" | "audit">("users");
  const [saving, setSaving] = useState("");
  useEffect(() => {
    Promise.all([fetch("/api/admin/controls"), fetch("/api/admin/audit"), fetch("/api/admin/users?hours=720")]).then(async ([a, b, c]) => {
      if (a.ok) { const rows = (await a.json()).controls as Control[]; const map: Record<string, Control> = {}; rows.forEach((row) => { map[row.user_hash] = row; }); setControls(map); }
      if (b.ok) setAudit((await b.json()).events as Audit[]);
      if (c.ok) setUsers((await c.json()).users as User[]);
    }).catch(() => setNotice("Admin data unavailable. Check Supabase configuration."));
  }, []);
  async function save(hash: string) {
    const blocked = (document.getElementById("blocked-" + hash) as HTMLSelectElement).value === "blocked";
    const raw = (document.getElementById("quota-" + hash) as HTMLInputElement).value;
    const quota = raw.trim() ? Number(raw) : null;
    if (quota !== null && (!Number.isInteger(quota) || quota < 100 || quota > 100000000)) { setNotice("Quota must be between 100 and 100,000,000 tokens."); return; }
    setSaving(hash); setNotice("");
    try {
      const response = await fetch("/api/admin/users/" + hash, { method: "PUT", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ is_blocked: blocked, daily_token_quota: quota }) });
      if (!response.ok) throw new Error((await response.json()).detail || "Could not save user controls.");
      setControls((previous) => ({ ...previous, [hash]: { user_hash: hash, is_blocked: blocked, daily_token_quota: quota } }));
      setNotice("User controls saved.");
      const refreshed = await fetch("/api/admin/audit"); if (refreshed.ok) setAudit((await refreshed.json()).events as Audit[]);
    } catch (error) { setNotice(error instanceof Error ? error.message : "Could not save user controls."); }
    finally { setSaving(""); }
  }
  return <section className="rounded-2xl border border-slate-200 bg-white p-5 shadow-sm dark:border-slate-800 dark:bg-slate-900">
    <div className="flex flex-wrap items-center justify-between gap-3"><div><h3 className="text-sm font-bold">User Access &amp; Quota Management</h3><p className="text-xs text-slate-500">Block anonymized sessions and set individual daily token budgets.</p></div>
      <div className="flex gap-2"><button onClick={() => setTab("users")} className="rounded-lg bg-slate-100 px-3 py-2 text-xs dark:bg-slate-800">Users</button><button onClick={() => setTab("audit")} className="rounded-lg bg-slate-100 px-3 py-2 text-xs dark:bg-slate-800">Audit Logs</button></div></div>
    {notice && <p role="status" className="mt-3 rounded-lg bg-slate-100 p-2 text-xs dark:bg-slate-800">{notice}</p>}
    {tab === "users" ? <><input value={search} onChange={(e) => setSearch(e.target.value)} placeholder="Search user hash" className="mt-4 w-full rounded-lg border bg-transparent px-3 py-2 text-sm dark:border-slate-700" />
      <div className="mt-3 overflow-x-auto"><table className="w-full text-left text-xs"><thead><tr><th className="py-2">User hash</th><th>Requests</th><th>Tokens</th><th>Status</th><th>Daily quota</th><th>Save</th></tr></thead><tbody>
        {users.filter((user) => user.user_hash.toLowerCase().includes(search.toLowerCase())).map((user) => { const row = controls[user.user_hash] || { user_hash: user.user_hash, is_blocked: false, daily_token_quota: null }; return <tr key={user.user_hash} className="border-t dark:border-slate-800"><td className="py-3 pr-3 font-mono">{user.user_hash}</td><td>{user.total_runs}</td><td>{user.total_tokens.toLocaleString()}</td><td className="pr-3"><select id={"blocked-" + user.user_hash} defaultValue={row.is_blocked ? "blocked" : "active"} className="rounded border bg-transparent p-1 dark:border-slate-700"><option value="active">Active</option><option value="blocked">Blocked</option></select></td><td className="pr-3"><input id={"quota-" + user.user_hash} type="number" min="100" defaultValue={row.daily_token_quota ?? ""} placeholder="Global default" className="w-28 rounded border bg-transparent px-2 py-1 dark:border-slate-700" /></td><td><button disabled={saving === user.user_hash} onClick={() => void save(user.user_hash)} className="rounded-lg bg-teal-600 px-3 py-1.5 text-white disabled:opacity-50">{saving === user.user_hash ? "Saving" : "Save"}</button></td></tr>; })}
      </tbody></table></div><p className="mt-2 text-[11px] text-slate-500">Set a custom token quota or leave blank to use the global default. Blocked sessions are rejected by the API.</p></> :
      <div className="mt-4 overflow-x-auto"><table className="w-full text-left text-xs"><thead><tr><th className="py-2">Timestamp</th><th>Admin</th><th>Action</th><th>User hash</th></tr></thead><tbody>{audit.map((row) => <tr key={row.id} className="border-t dark:border-slate-800"><td className="py-2 pr-3">{new Date(row.created_at).toLocaleString()}</td><td className="pr-3">{row.admin_email}</td><td className="pr-3">{row.action}</td><td className="font-mono">{row.target_hash || "—"}</td></tr>)}</tbody></table></div>}
  </section>;
}
