import assert from "node:assert/strict";
import { afterEach, test } from "node:test";
import React from "react";
import { cleanup, render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";

import AppModule from "./App.tsx";

const { ChatPage, StaffPage } = AppModule;

const originalFetch = globalThis.fetch;

afterEach(() => {
  cleanup();
  globalThis.fetch = originalFetch;
  window.history.replaceState({}, "", "/");
});

test("chat sends language and session, shows confirmation replies and disclaimer", async () => {
  const user = userEvent.setup();
  const chatRequests = [];
  globalThis.fetch = async (url, init = {}) => {
    if (String(url).startsWith("/api/doctors")) {
      return Response.json([]);
    }
    if (String(url) === "/api/chat") {
      chatRequests.push(JSON.parse(init.body));
      const confirming = chatRequests.length === 2;
      return Response.json({
        session_id: "synthetic-session",
        reply: confirming ? "Your request is confirmed." : "Please confirm.",
        quick_replies: confirming ? [] : ["Yes", "No"],
        flags: {
          emergency: false,
          handoff: false,
          needs_verification: false,
        },
      });
    }
    throw new Error(`Unexpected request: ${String(url)}`);
  };

  render(React.createElement(ChatPage));
  await screen.findByRole("option", { name: "Select a doctor" });
  assert.ok(
    screen.getByText(/Automated assistant, not a doctor\./i),
  );
  await user.click(screen.getByRole("button", { name: "Roman Urdu" }));
  await user.type(
    screen.getByRole("textbox", { name: "Message to AutoClinic" }),
    "Mujhe appointment chahiye",
  );
  await user.click(screen.getByRole("button", { name: "Send message" }));
  assert.ok(await screen.findByText("Please confirm."));
  await user.click(await screen.findByRole("button", { name: "Yes" }));
  assert.ok(await screen.findByText("Your request is confirmed."));

  assert.equal(chatRequests[0].language_hint, "roman_ur");
  assert.equal(chatRequests[1].session_id, "synthetic-session");
  assert.equal(chatRequests[1].message, "Yes");
});

test("chat presents an urgent emergency card when the API flags risk", async () => {
  const user = userEvent.setup();
  globalThis.fetch = async (url) => {
    if (String(url).startsWith("/api/doctors")) return Response.json([]);
    if (String(url) === "/api/chat") {
      return Response.json({
        session_id: "synthetic-emergency-session",
        reply: "Please contact local emergency services.",
        quick_replies: [],
        flags: {
          emergency: true,
          handoff: true,
          needs_verification: false,
        },
      });
    }
    throw new Error(`Unexpected request: ${String(url)}`);
  };

  render(React.createElement(ChatPage));
  await screen.findByRole("option", { name: "Select a doctor" });
  await user.type(
    screen.getByRole("textbox", { name: "Message to AutoClinic" }),
    "Emergency test message",
  );
  await user.click(screen.getByRole("button", { name: "Send message" }));

  assert.ok(await screen.findByRole("alert"));
  assert.ok(screen.getByText("Urgent support needed"));
});

test("slot picker places the selected time and reference into the chat draft", async () => {
  const user = userEvent.setup();
  globalThis.fetch = async (url) => {
    const path = String(url);
    if (path.startsWith("/api/doctors?")) {
      return Response.json([
        {
          id: "doctor-1",
          name: "Synthetic Dr. Ayesha",
          specialty: "General Practice",
          specialty_ur_roman: null,
          clinic_id: "clinic-1",
          clinic: "Synthetic Clinic",
          city: "Test City",
          fee_pkr: 1200,
          languages: ["en"],
        },
      ]);
    }
    if (path.includes("/api/doctors/doctor-1/slots?")) {
      return Response.json([
        {
          id: "slot-1",
          start_at: "2030-01-03T04:30:00+00:00",
          end_at: "2030-01-03T05:00:00+00:00",
          timezone: "Asia/Karachi",
        },
      ]);
    }
    throw new Error(`Unexpected request: ${path}`);
  };

  render(React.createElement(ChatPage));
  await screen.findByRole("option", { name: /Synthetic Dr\. Ayesha/ });
  await user.selectOptions(
    screen.getByRole("combobox", { name: "Choose a doctor" }),
    "doctor-1",
  );
  const slot = await screen.findByRole("button", {
    name: /Synthetic Dr\. Ayesha|Jan 3, 2030/,
  });
  await user.click(slot);

  const draft = screen.getByRole("textbox", { name: "Message to AutoClinic" });
  assert.match(draft.value, /Synthetic Dr\. Ayesha/);
  assert.match(draft.value, /slot reference slot-1/);
});

test("staff view loads masked records and resolves an open handoff", async () => {
  const user = userEvent.setup();
  let resolved = false;
  globalThis.fetch = async (url, init = {}) => {
    const path = String(url);
    if (path.includes("/api/admin/handoffs/") && init.method === "POST") {
      resolved = true;
      return Response.json({ id: "handoff-1", status: "resolved" });
    }
    if (path.startsWith("/api/admin/handoffs")) {
      return Response.json([
        {
          id: "handoff-1",
          session_id: null,
          reason: "clinical",
          summary_masked: "Synthetic masked handoff",
          status: resolved ? "resolved" : "open",
          created_at: "2030-01-01T10:00:00Z",
        },
      ]);
    }
    if (path.startsWith("/api/admin/appointments")) return Response.json([]);
    if (path.startsWith("/api/admin/llm-usage")) return Response.json([]);
    throw new Error(`Unexpected request: ${path}`);
  };

  render(React.createElement(StaffPage));
  await user.type(
    screen.getByLabelText("Admin bearer token"),
    "synthetic-token",
  );
  await user.click(screen.getByRole("button", { name: "Connect" }));
  assert.ok(await screen.findByText("Synthetic masked handoff"));
  await user.click(screen.getByRole("button", { name: "Mark resolved" }));
  await waitFor(() => {
    assert.equal(screen.queryByText("Synthetic masked handoff"), null);
  });
  assert.equal(resolved, true);
});
