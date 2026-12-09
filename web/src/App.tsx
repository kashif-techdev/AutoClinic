import { FormEvent, useEffect, useRef, useState } from "react";

import {
  ChatFlags,
  Doctor,
  Handoff,
  LLMCall,
  Slot,
  StaffAppointment,
  getDoctors,
  getSlots,
  getStaffData,
  resolveHandoff,
  sendChat,
  verifyIdentity,
} from "./api";
import type { Language } from "./api";

interface ChatMessage {
  id: string;
  role: "assistant" | "user";
  content: string;
}

const EMPTY_FLAGS: ChatFlags = {
  emergency: false,
  handoff: false,
  needs_verification: false,
};

function messageId(): string {
  return `${Date.now()}-${Math.random().toString(16).slice(2)}`;
}

export default function App() {
  return window.location.pathname === "/staff" ? <StaffPage /> : <ChatPage />;
}

export function ChatPage() {
  const [language, setLanguage] = useState<Language>("en");
  const [sessionId, setSessionId] = useState<string>();
  const [messages, setMessages] = useState<ChatMessage[]>([
    {
      id: "welcome",
      role: "assistant",
      content:
        "Hello — I can help you find a clinic, browse doctors, and manage appointments. What would you like to do?",
    },
  ]);
  const [draft, setDraft] = useState("");
  const [quickReplies, setQuickReplies] = useState<string[]>([]);
  const [flags, setFlags] = useState(EMPTY_FLAGS);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();
  const [verificationMessage, setVerificationMessage] = useState<string>();
  const [verificationBusy, setVerificationBusy] = useState(false);
  const [phone, setPhone] = useState("");
  const [dob, setDob] = useState("");
  const [otp, setOtp] = useState("");
  const inputRef = useRef<HTMLTextAreaElement>(null);
  const transcriptRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    transcriptRef.current?.scrollTo({
      top: transcriptRef.current.scrollHeight,
      behavior: "smooth",
    });
  }, [messages, busy]);

  async function submitMessage(text: string) {
    const message = text.trim();
    if (!message || busy) return;
    setMessages((current) => [
      ...current,
      { id: messageId(), role: "user", content: message },
    ]);
    setDraft("");
    setQuickReplies([]);
    setError(undefined);
    setBusy(true);
    try {
      const result = await sendChat(message, language, sessionId);
      setSessionId(result.session_id);
      setFlags(result.flags);
      setMessages((current) => [
        ...current,
        { id: messageId(), role: "assistant", content: result.reply },
      ]);
      setQuickReplies(result.quick_replies);
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "The assistant could not be reached. Please try again.",
      );
    } finally {
      setBusy(false);
      inputRef.current?.focus();
    }
  }

  function onSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitMessage(draft);
  }

  async function onVerify(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!sessionId || verificationBusy) return;
    setVerificationBusy(true);
    setVerificationMessage(undefined);
    try {
      const result = await verifyIdentity(sessionId, phone, dob, otp);
      if (result.verified) {
        setFlags((current) => ({ ...current, needs_verification: false }));
        setPhone("");
        setDob("");
        setOtp("");
        setVerificationMessage("Identity verified for this conversation.");
      } else {
        setVerificationMessage(
          `Verification was not successful. ${result.attempts_remaining} attempts remain.`,
        );
      }
    } catch (requestError) {
      setVerificationMessage(
        requestError instanceof Error
          ? requestError.message
          : "Verification is temporarily unavailable.",
      );
    } finally {
      setVerificationBusy(false);
    }
  }

  return (
    <div className="min-h-screen bg-paper text-ink">
      <header className="mx-auto flex max-w-7xl items-center justify-between px-5 py-5 sm:px-8">
        <a className="brand-lockup" href="/" aria-label="AutoClinic home">
          <span className="brand-mark" aria-hidden="true">
            +
          </span>
          <span>
            <strong>autoclinic</strong>
            <small>CARE, COORDINATED</small>
          </span>
        </a>
        <a className="nav-link" href="/staff">
          Staff portal <span aria-hidden="true">↗</span>
        </a>
      </header>

      <main className="mx-auto max-w-7xl px-5 pb-12 sm:px-8">
        <section className="mb-6 flex flex-col gap-5 rounded-3xl bg-ink px-6 py-7 text-white shadow-card sm:flex-row sm:items-end sm:justify-between sm:px-9 sm:py-8">
          <div>
            <p className="eyebrow text-moss">YOUR CLINIC, A LITTLE CLOSER</p>
            <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
              A calmer way to
              <br className="sm:hidden" /> plan your visit.
            </h1>
          </div>
          <p className="max-w-sm text-sm leading-6 text-white/75">
            Find a clinic, explore real availability, and get help with
            appointment logistics in English or Roman Urdu.
          </p>
        </section>

        <div
          className="sticky top-2 z-20 mb-6 flex items-start gap-3 rounded-2xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-950 shadow-sm"
          role="note"
        >
          <span className="mt-0.5 text-lg" aria-hidden="true">
            ◉
          </span>
          <p>
            <strong>Automated assistant, not a doctor.</strong> Demo with fake
            data only. No diagnosis or treatment advice.
          </p>
        </div>

        <div className="grid items-start gap-6 lg:grid-cols-[minmax(0,1.55fr)_minmax(300px,0.8fr)]">
          <section className="overflow-hidden rounded-3xl border border-ink/10 bg-white shadow-card">
            <div className="flex items-center justify-between border-b border-ink/10 px-5 py-4 sm:px-7">
              <div className="flex items-center gap-3">
                <span className="assistant-avatar" aria-hidden="true">
                  A
                </span>
                <div>
                  <h2 className="font-semibold">AutoClinic assistant</h2>
                  <p className="text-xs text-ink/55">Appointment support</p>
                </div>
              </div>
              <div
                className="inline-flex rounded-full bg-paper p-1"
                role="group"
                aria-label="Conversation language"
              >
                <button
                  type="button"
                  className={`language-button ${language === "en" ? "language-button-active" : ""}`}
                  aria-pressed={language === "en"}
                  onClick={() => setLanguage("en")}
                >
                  English
                </button>
                <button
                  type="button"
                  className={`language-button ${language === "roman_ur" ? "language-button-active" : ""}`}
                  aria-pressed={language === "roman_ur"}
                  onClick={() => setLanguage("roman_ur")}
                >
                  Roman Urdu
                </button>
              </div>
            </div>

            {flags.emergency && (
              <div className="emergency-card" role="alert">
                <span className="emergency-icon" aria-hidden="true">
                  !
                </span>
                <div>
                  <h3 className="font-semibold">Urgent support needed</h3>
                  <p className="mt-1 text-sm leading-5">
                    If someone may be in immediate danger, contact your local
                    emergency service now. The clinic team has been alerted.
                  </p>
                </div>
              </div>
            )}

            {flags.handoff && (
              <div className="mx-5 mt-4 rounded-xl border border-leaf/20 bg-moss/60 px-4 py-3 text-sm sm:mx-7">
                Your request has been flagged for clinic staff follow-up.
              </div>
            )}

            <div
              className="transcript"
              aria-live="polite"
              aria-label="Conversation"
              ref={transcriptRef}
            >
              {messages.map((message) => (
                <div
                  key={message.id}
                  className={`message-row ${message.role === "user" ? "message-row-user" : ""}`}
                >
                  {message.role === "assistant" && (
                    <span className="message-avatar" aria-hidden="true">
                      A
                    </span>
                  )}
                  <p
                    className={`message-bubble ${message.role === "user" ? "message-bubble-user" : "message-bubble-assistant"}`}
                  >
                    {message.content}
                  </p>
                </div>
              ))}
              {busy && (
                <div
                  className="message-row"
                  aria-label="Assistant is typing"
                  role="status"
                >
                  <span className="message-avatar" aria-hidden="true">
                    A
                  </span>
                  <span className="typing-indicator" aria-hidden="true">
                    <i />
                    <i />
                    <i />
                  </span>
                </div>
              )}
            </div>

            {quickReplies.length > 0 && (
              <div className="flex flex-wrap gap-2 px-5 pb-3 sm:px-7">
                {quickReplies.map((reply) => (
                  <button
                    className="quick-reply"
                    key={reply}
                    onClick={() => void submitMessage(reply)}
                    type="button"
                  >
                    {reply}
                  </button>
                ))}
              </div>
            )}

            {flags.needs_verification && sessionId && (
              <form className="verification-panel" onSubmit={onVerify}>
                <div>
                  <h3 className="font-semibold">Verify your identity</h3>
                  <p className="mt-1 text-xs leading-5 text-ink/60">
                    This demo check is needed before viewing or changing
                    appointments. Use synthetic details only.
                  </p>
                </div>
                <div className="grid gap-3 sm:grid-cols-2">
                  <label className="field-label">
                    Phone number
                    <input
                      autoComplete="off"
                      maxLength={64}
                      onChange={(event) => setPhone(event.target.value)}
                      required
                      type="tel"
                      value={phone}
                    />
                  </label>
                  <label className="field-label">
                    Date of birth
                    <input
                      autoComplete="off"
                      onChange={(event) => setDob(event.target.value)}
                      required
                      type="date"
                      value={dob}
                    />
                  </label>
                  <label className="field-label sm:col-span-2">
                    Demo OTP
                    <input
                      autoComplete="one-time-code"
                      maxLength={32}
                      onChange={(event) => setOtp(event.target.value)}
                      required
                      type="text"
                      value={otp}
                    />
                  </label>
                </div>
                {verificationMessage && (
                  <p className="text-sm" role="status">
                    {verificationMessage}
                  </p>
                )}
                <button
                  className="button-primary self-start"
                  disabled={verificationBusy}
                  type="submit"
                >
                  {verificationBusy ? "Checking…" : "Verify details"}
                </button>
              </form>
            )}

            {error && (
              <p className="mx-5 mb-3 rounded-xl bg-red-50 px-4 py-3 text-sm text-red-800 sm:mx-7" role="alert">
                {error}
              </p>
            )}
            <form className="composer" onSubmit={onSubmit}>
              <label className="sr-only" htmlFor="chat-message">
                Message to AutoClinic
              </label>
              <textarea
                id="chat-message"
                maxLength={4000}
                onChange={(event) => setDraft(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter" && !event.shiftKey) {
                    event.preventDefault();
                    void submitMessage(draft);
                  }
                }}
                placeholder={
                  language === "roman_ur"
                    ? "Yahan apna paigham likhein…"
                    : "Ask about clinics, doctors, or appointments…"
                }
                ref={inputRef}
                rows={2}
                value={draft}
              />
              <button
                aria-label="Send message"
                className="send-button"
                disabled={!draft.trim() || busy}
                type="submit"
              >
                <span aria-hidden="true">↑</span>
              </button>
            </form>
            <p className="px-5 pb-4 text-center text-[11px] text-ink/45 sm:px-7">
              Synthetic demo only · Do not enter real patient details
            </p>
          </section>

          <SlotPicker
            language={language}
            onChoose={(text) => {
              setDraft(text);
              inputRef.current?.focus();
            }}
          />
        </div>
      </main>
      <footer className="mx-auto flex max-w-7xl flex-col gap-2 px-5 pb-8 text-xs text-ink/50 sm:flex-row sm:justify-between sm:px-8">
        <span>AutoClinic · A portfolio demonstration</span>
        <span>All people, clinics, and records are synthetic.</span>
      </footer>
    </div>
  );
}

function SlotPicker({
  language,
  onChoose,
}: {
  language: Language;
  onChoose: (text: string) => void;
}) {
  const [doctors, setDoctors] = useState<Doctor[]>([]);
  const [selectedDoctor, setSelectedDoctor] = useState("");
  const [slots, setSlots] = useState<Slot[]>([]);
  const [loadingDoctors, setLoadingDoctors] = useState(true);
  const [loadingSlots, setLoadingSlots] = useState(false);
  const [error, setError] = useState<string>();
  const slotRequestId = useRef(0);

  useEffect(() => {
    let active = true;
    getDoctors()
      .then((items) => {
        if (active) setDoctors(items);
      })
      .catch((requestError: unknown) => {
        if (active) {
          setError(
            requestError instanceof Error
              ? requestError.message
              : "Doctor list is unavailable.",
          );
        }
      })
      .finally(() => {
        if (active) setLoadingDoctors(false);
      });
    return () => {
      active = false;
    };
  }, []);

  async function loadSlots(doctorId: string) {
    const requestId = ++slotRequestId.current;
    setSelectedDoctor(doctorId);
    setSlots([]);
    setError(undefined);
    if (!doctorId) {
      setLoadingSlots(false);
      return;
    }
    setLoadingSlots(true);
    const start = new Date();
    const end = new Date(start.getTime() + 14 * 24 * 60 * 60 * 1000);
    try {
      const available = await getSlots(
        doctorId,
        start.toISOString(),
        end.toISOString(),
      );
      if (requestId === slotRequestId.current) setSlots(available);
    } catch (requestError) {
      if (requestId === slotRequestId.current) {
        setError(
          requestError instanceof Error
            ? requestError.message
            : "Availability is unavailable.",
        );
      }
    } finally {
      if (requestId === slotRequestId.current) setLoadingSlots(false);
    }
  }

  function describeSlot(slot: Slot): string {
    const locale = language === "roman_ur" ? "en-PK" : "en-US";
    return new Intl.DateTimeFormat(locale, {
      dateStyle: "medium",
      timeStyle: "short",
      timeZone: slot.timezone,
    }).format(new Date(slot.start_at));
  }

  const doctor = doctors.find((item) => item.id === selectedDoctor);

  return (
    <aside className="rounded-3xl border border-ink/10 bg-white p-5 shadow-card sm:p-6">
      <div className="flex items-start justify-between gap-3">
        <div>
          <p className="eyebrow text-leaf">LIVE AVAILABILITY</p>
          <h2 className="mt-1 text-xl font-semibold">Find a time</h2>
        </div>
        <span className="availability-icon" aria-hidden="true">
          ◷
        </span>
      </div>
      <p className="mt-2 text-sm leading-6 text-ink/60">
        Browse the next 14 days. Choose a slot to ask the assistant about
        booking; nothing is reserved here.
      </p>
      <label className="field-label mt-5">
        Doctor
        <select
          aria-label="Choose a doctor"
          disabled={loadingDoctors}
          onChange={(event) => void loadSlots(event.target.value)}
          value={selectedDoctor}
        >
          <option value="">
            {loadingDoctors ? "Loading doctors…" : "Select a doctor"}
          </option>
          {doctors.map((item) => (
            <option key={item.id} value={item.id}>
              {item.name} · {item.specialty}
            </option>
          ))}
        </select>
      </label>
      {doctor && (
        <div className="doctor-summary">
          <span className="doctor-initial" aria-hidden="true">
            {doctor.name.slice(0, 1)}
          </span>
          <div className="min-w-0">
            <p className="truncate font-medium">{doctor.name}</p>
            <p className="truncate text-xs text-ink/55">
              {doctor.clinic} · {doctor.city}
            </p>
          </div>
          <span className="ml-auto whitespace-nowrap text-xs font-semibold text-leaf">
            PKR {doctor.fee_pkr.toLocaleString()}
          </span>
        </div>
      )}
      {loadingSlots && (
        <p className="mt-5 text-sm text-ink/60" role="status">
          Checking availability…
        </p>
      )}
      {!loadingSlots && selectedDoctor && slots.length === 0 && !error && (
        <p className="mt-5 rounded-xl bg-paper px-4 py-3 text-sm text-ink/65">
          No open times found in this 14-day window.
        </p>
      )}
      {slots.length > 0 && (
        <ul className="mt-4 space-y-2" aria-label="Available appointment slots">
          {slots.map((slot) => (
            <li key={slot.id}>
              <button
                className="slot-option"
                onClick={() =>
                  onChoose(
                    `Please help me book ${doctor?.name} at ${describeSlot(slot)} (${slot.timezone}, slot reference ${slot.id}).`,
                  )
                }
                type="button"
              >
                <span>
                  <strong>{describeSlot(slot)}</strong>
                  <small>{slot.timezone}</small>
                </span>
                <span aria-hidden="true">→</span>
              </button>
            </li>
          ))}
        </ul>
      )}
      {error && (
        <p className="mt-4 text-sm text-red-700" role="alert">
          {error}
        </p>
      )}
      <p className="mt-5 border-t border-ink/10 pt-4 text-xs leading-5 text-ink/50">
        Availability can change. The assistant will confirm the exact clinic,
        time, and fee before booking.
      </p>
    </aside>
  );
}

export function StaffPage() {
  const [token, setToken] = useState("");
  const [data, setData] = useState<{
    handoffs: Handoff[];
    appointments: StaffAppointment[];
    calls: LLMCall[];
  }>();
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string>();

  async function refresh(accessToken = token) {
    if (!accessToken.trim()) {
      setError("Enter the configured admin token to continue.");
      return;
    }
    setBusy(true);
    setError(undefined);
    try {
      setData(await getStaffData(accessToken.trim()));
    } catch (requestError) {
      setData(undefined);
      setError(
        requestError instanceof Error
          ? requestError.message
          : "Staff data is unavailable.",
      );
    } finally {
      setBusy(false);
    }
  }

  async function onResolve(handoffId: string) {
    try {
      await resolveHandoff(token.trim(), handoffId);
      await refresh();
    } catch (requestError) {
      setError(
        requestError instanceof Error
          ? requestError.message
          : "The handoff could not be updated.",
      );
    }
  }

  const openHandoffs =
    data?.handoffs.filter((handoff) => handoff.status === "open") ?? [];
  const upcomingAppointments =
    data?.appointments.filter(
      (appointment) =>
        appointment.status === "confirmed" &&
        new Date(appointment.start_at).getTime() > Date.now(),
    ) ?? [];
  const totalTokens =
    data?.calls.reduce(
      (sum, call) => sum + call.input_tokens + call.output_tokens,
      0,
    ) ?? 0;
  const pricedCalls =
    data?.calls.filter((call) => call.estimated_cost_usd !== null) ?? [];
  const totalCost = pricedCalls.reduce(
    (sum, call) => sum + Number(call.estimated_cost_usd),
    0,
  );

  return (
    <div className="min-h-screen bg-paper text-ink">
      <header className="mx-auto flex max-w-7xl items-center justify-between px-5 py-5 sm:px-8">
        <a className="brand-lockup" href="/" aria-label="AutoClinic home">
          <span className="brand-mark" aria-hidden="true">
            +
          </span>
          <span>
            <strong>autoclinic</strong>
            <small>STAFF WORKSPACE</small>
          </span>
        </a>
        <a className="nav-link" href="/">
          ← Patient chat
        </a>
      </header>

      <main className="mx-auto max-w-7xl px-5 pb-12 sm:px-8">
        <div className="mb-7 flex flex-col gap-4 sm:flex-row sm:items-end sm:justify-between">
          <div>
            <p className="eyebrow text-leaf">PRIVATE STAFF VIEW</p>
            <h1 className="mt-2 text-3xl font-semibold tracking-tight sm:text-4xl">
              Clinic overview
            </h1>
          </div>
          {!data && (
            <form
              className="flex w-full flex-col gap-2 sm:w-auto sm:flex-row"
              onSubmit={(event) => {
                event.preventDefault();
                void refresh();
              }}
            >
              <label className="sr-only" htmlFor="admin-token">
                Admin bearer token
              </label>
              <input
                autoComplete="off"
                className="token-input"
                id="admin-token"
                onChange={(event) => setToken(event.target.value)}
                placeholder="Enter admin token"
                type="password"
                value={token}
              />
              <button className="button-primary" disabled={busy} type="submit">
                {busy ? "Connecting…" : "Connect"}
              </button>
            </form>
          )}
        </div>

        <div
          className="mb-6 flex items-start gap-3 rounded-2xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-950"
          role="note"
        >
          <span aria-hidden="true">◉</span>
          <p>
            <strong>Demo workspace.</strong> All displayed records are
            synthetic. Appointment rows intentionally omit patient identifiers.
          </p>
        </div>

        {error && (
          <p className="mb-5 rounded-xl bg-red-50 px-4 py-3 text-sm text-red-800" role="alert">
            {error}
          </p>
        )}
        {data && (
          <>
            <section
              className="mb-6 grid gap-4 sm:grid-cols-2 lg:grid-cols-4"
              aria-label="Usage summary"
            >
              <MetricCard
                label="Open handoffs"
                value={String(openHandoffs.length)}
                note="Awaiting clinic follow-up"
              />
              <MetricCard
                label="Upcoming visits"
                value={String(upcomingAppointments.length)}
                note="Confirmed appointments"
              />
              <MetricCard
                label="LLM tokens"
                value={totalTokens.toLocaleString()}
                note={`${data.calls.length} recorded calls`}
              />
              <MetricCard
                label="Estimated cost"
                value={
                  pricedCalls.length
                    ? `$${totalCost.toFixed(4)}`
                    : "Not priced"
                }
                note={
                  pricedCalls.length
                    ? `${pricedCalls.length} calls with configured prices`
                    : "Add provider rates to pricing.yaml"
                }
              />
            </section>

            <section className="staff-section" aria-labelledby="handoff-heading">
              <div className="staff-section-heading">
                <div>
                  <p className="eyebrow text-leaf">NEEDS ATTENTION</p>
                  <h2 id="handoff-heading">Open handoffs</h2>
                </div>
                <span className="count-pill">{openHandoffs.length}</span>
              </div>
              {openHandoffs.length === 0 ? (
                <p className="empty-state">No open handoffs right now.</p>
              ) : (
                <ul className="divide-y divide-ink/10">
                  {openHandoffs.map((handoff) => (
                    <HandoffRow
                      handoff={handoff}
                      key={handoff.id}
                      onResolve={() => void onResolve(handoff.id)}
                    />
                  ))}
                </ul>
              )}
            </section>

            <section
              className="staff-section mt-6"
              aria-labelledby="appointments-heading"
            >
              <div className="staff-section-heading">
                <div>
                  <p className="eyebrow text-leaf">SCHEDULE</p>
                  <h2 id="appointments-heading">Upcoming appointments</h2>
                </div>
                <span className="count-pill">{upcomingAppointments.length}</span>
              </div>
              {upcomingAppointments.length === 0 ? (
                <p className="empty-state">No upcoming appointments.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="staff-table">
                    <thead>
                      <tr>
                        <th scope="col">Date and time</th>
                        <th scope="col">Doctor</th>
                        <th scope="col">Clinic</th>
                        <th scope="col">Status</th>
                      </tr>
                    </thead>
                    <tbody>
                      {upcomingAppointments.map((appointment) => (
                        <tr key={appointment.id}>
                          <td>
                            {formatDate(appointment.start_at, appointment.timezone)}
                          </td>
                          <td>{appointment.doctor}</td>
                          <td>{appointment.clinic}</td>
                          <td>
                            <span className="status-pill">Confirmed</span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>

            <section
              className="staff-section mt-6"
              aria-labelledby="usage-heading"
            >
              <div className="staff-section-heading">
                <div>
                  <p className="eyebrow text-leaf">MODEL ACTIVITY</p>
                  <h2 id="usage-heading">Recent LLM usage</h2>
                </div>
              </div>
              {data.calls.length === 0 ? (
                <p className="empty-state">No model calls recorded yet.</p>
              ) : (
                <div className="overflow-x-auto">
                  <table className="staff-table">
                    <thead>
                      <tr>
                        <th scope="col">Role</th>
                        <th scope="col">Provider / model</th>
                        <th scope="col">Tokens</th>
                        <th scope="col">Est. cost</th>
                      </tr>
                    </thead>
                    <tbody>
                      {data.calls.map((call, index) => (
                        <tr key={`${call.role}-${call.provider}-${index}`}>
                          <td>{call.role}</td>
                          <td>
                            {call.provider} / {call.model}
                          </td>
                          <td>
                            {(call.input_tokens + call.output_tokens).toLocaleString()}
                          </td>
                          <td>
                            {call.estimated_cost_usd
                              ? `$${Number(call.estimated_cost_usd).toFixed(4)}`
                              : "Not priced"}
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </div>
              )}
            </section>
          </>
        )}
      </main>
    </div>
  );
}

function MetricCard({
  label,
  value,
  note,
}: {
  label: string;
  value: string;
  note: string;
}) {
  return (
    <article className="metric-card">
      <p className="text-xs font-semibold uppercase tracking-wide text-ink/55">
        {label}
      </p>
      <p className="mt-2 text-3xl font-semibold tracking-tight">{value}</p>
      <p className="mt-1 text-xs text-ink/50">{note}</p>
    </article>
  );
}

function HandoffRow({
  handoff,
  onResolve,
}: {
  handoff: Handoff;
  onResolve: () => void;
}) {
  return (
    <li className="flex flex-col gap-4 py-4 sm:flex-row sm:items-center sm:justify-between">
      <div className="min-w-0">
        <div className="flex flex-wrap items-center gap-2">
          <span className="reason-pill">{handoff.reason.replaceAll("_", " ")}</span>
          <time className="text-xs text-ink/50" dateTime={handoff.created_at}>
            {formatDate(handoff.created_at)}
          </time>
        </div>
        <p className="mt-2 text-sm text-ink/75">{handoff.summary_masked}</p>
      </div>
      <button className="button-secondary shrink-0" onClick={onResolve} type="button">
        Mark resolved
      </button>
    </li>
  );
}

function formatDate(value: string, timezone?: string): string {
  return new Intl.DateTimeFormat("en-PK", {
    dateStyle: "medium",
    timeStyle: "short",
    ...(timezone ? { timeZone: timezone } : {}),
  }).format(new Date(value));
}
