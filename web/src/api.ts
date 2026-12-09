export type Language = "en" | "roman_ur";

export interface ChatFlags {
  emergency: boolean;
  handoff: boolean;
  needs_verification: boolean;
}

export interface ChatResult {
  session_id: string;
  reply: string;
  quick_replies: string[];
  flags: ChatFlags;
}

export interface VerificationResult {
  status: string;
  verified: boolean;
  attempts_remaining: number;
  locked_until: string | null;
}

export interface Doctor {
  id: string;
  name: string;
  specialty: string;
  specialty_ur_roman: string | null;
  clinic_id: string;
  clinic: string;
  city: string;
  fee_pkr: number;
  languages: string[];
}

export interface Slot {
  id: string;
  start_at: string;
  end_at: string;
  timezone: string;
}

export interface Handoff {
  id: string;
  session_id: string | null;
  reason: string;
  summary_masked: string;
  status: string;
  created_at: string;
}

export interface StaffAppointment {
  id: string;
  status: string;
  doctor: string;
  clinic: string;
  start_at: string;
  timezone: string;
}

export interface LLMCall {
  role: string;
  provider: string;
  model: string;
  input_tokens: number;
  output_tokens: number;
  estimated_cost_usd: string | null;
}

interface ErrorResponse {
  error?: {
    message?: string;
  };
}

async function request<T>(
  path: string,
  init?: RequestInit,
): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: {
      ...(init?.headers ?? {}),
      ...(init?.body ? { "Content-Type": "application/json" } : {}),
    },
  });
  let payload: unknown;
  try {
    payload = await response.json();
  } catch {
    throw new Error("The server returned an unreadable response.");
  }
  if (!response.ok) {
    const message = (payload as ErrorResponse)?.error?.message;
    throw new Error(message || `Request failed (${response.status}).`);
  }
  return payload as T;
}

export function sendChat(
  message: string,
  language: Language,
  sessionId?: string,
): Promise<ChatResult> {
  return request<ChatResult>("/api/chat", {
    method: "POST",
    body: JSON.stringify({
      message,
      language_hint: language,
      ...(sessionId ? { session_id: sessionId } : {}),
    }),
  });
}

export function verifyIdentity(
  sessionId: string,
  phone: string,
  dob: string,
  otp: string,
): Promise<VerificationResult> {
  return request<VerificationResult>("/api/auth/verify", {
    method: "POST",
    body: JSON.stringify({ session_id: sessionId, phone, dob, otp }),
  });
}

export function getDoctors(): Promise<Doctor[]> {
  return request<Doctor[]>("/api/doctors?limit=100");
}

export function getSlots(
  doctorId: string,
  startAt: string,
  endAt: string,
): Promise<Slot[]> {
  const params = new URLSearchParams({ start_at: startAt, end_at: endAt });
  return request<Slot[]>(`/api/doctors/${doctorId}/slots?${params}`);
}

function adminRequest<T>(path: string, token: string): Promise<T> {
  return request<T>(path, {
    headers: { Authorization: `Bearer ${token}` },
  });
}

export function getStaffData(token: string): Promise<{
  handoffs: Handoff[];
  appointments: StaffAppointment[];
  calls: LLMCall[];
}> {
  return Promise.all([
    adminRequest<Handoff[]>("/api/admin/handoffs?limit=100", token),
    adminRequest<StaffAppointment[]>("/api/admin/appointments?limit=100", token),
    adminRequest<LLMCall[]>("/api/admin/llm-usage?limit=100", token),
  ]).then(([handoffs, appointments, calls]) => ({
    handoffs,
    appointments,
    calls,
  }));
}

export function resolveHandoff(token: string, handoffId: string): Promise<void> {
  return request<void>(`/api/admin/handoffs/${handoffId}/resolve`, {
    method: "POST",
    headers: { Authorization: `Bearer ${token}` },
  });
}
