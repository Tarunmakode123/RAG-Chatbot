-- Run in the Supabase SQL Editor before enabling Admin & Users controls.
create table if not exists public.admin_user_controls (
  user_hash text primary key check (length(user_hash) between 8 and 64),
  is_blocked boolean not null default false,
  daily_token_quota integer check (daily_token_quota is null or daily_token_quota >= 100),
  note text,
  updated_by text not null,
  updated_at timestamptz not null default now()
);

create table if not exists public.admin_audit_logs (
  id bigint generated always as identity primary key,
  admin_email text not null,
  action text not null,
  target_hash text,
  details jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);
create index if not exists admin_audit_logs_created_at_idx
  on public.admin_audit_logs (created_at desc);
alter table public.admin_user_controls enable row level security;
alter table public.admin_audit_logs enable row level security;
-- No anon/authenticated policies: only the server-side service-role key may access these tables.
