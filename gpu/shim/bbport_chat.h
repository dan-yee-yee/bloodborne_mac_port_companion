// SPDX-FileCopyrightText: Copyright 2026 dan-yee-yee
// SPDX-License-Identifier: GPL-2.0-or-later
// bbport: in-game chat panel state and file I/O. The overlay (bbport_overlay.cpp) draws it; an
// external process (models/chat_bridge.py) answers. BB_CHAT_DIR=<dir> enables it:
//   <dir>/chat_in.jsonl   appended here, one {"role":"user","text":"..."} per line
//   <dir>/chat_out.jsonl  tailed from the end at startup: {"role":"assistant","text":"..."}
//                         also {"role":"user","text":"..."} (a spoken message, shown as "you:") and
//                         {"role":"voice","text":"listening"} (button state)
//   <dir>/voice_cmd.jsonl appended by the Mic button ({"cmd":"toggle"}) and the voice key
//                         (bbport.ini voice_key/voice_mode): {"cmd":"start"} / {"cmd":"stop"}
//                         (hold mode), {"cmd":"toggle"} (toggle mode). start while listening and
//                         stop while idle do nothing.
// All file I/O happens on a worker thread; the calls below never block the caller on I/O.

#pragma once

#include <string>
#include <vector>

namespace BbChat {

struct Line {
    bool user;
    std::string text;
};

/// Starts the worker once when BB_CHAT_DIR is set (call from BbOverlay::Init).
void Init();
/// BB_CHAT_DIR was set: the hotkey and panel are available.
bool Enabled();
/// Queue one user message (also shown in the history at once).
void Send(const std::string& text);
/// Voice button: asks the external voice process (tools/voice/voice.py --daemon) to start/stop
/// listening by appending {"cmd":"toggle"} to <dir>/voice_cmd.jsonl. The reply text arrives like
/// any other (chat_out.jsonl), so it lands in the same chat window.
void VoiceToggle();
/// Voice key, hold mode: start listening (key down) / stop, transcribe and send (key up).
/// Same file and order as VoiceToggle.
void VoiceStart();
void VoiceStop();
/// State the voice process last reported ({"role":"voice","text":"listening|transcribing|"}): "" = idle.
std::string VoiceState();
/// The last Mic click got no state report from the voice process within 2 s (for 10 s after the
/// click): it is probably not running.
bool VoiceNoAnswer();
/// Copy of the history (oldest first).
void Snapshot(std::vector<Line>& out);
/// A user message was sent and no reply has arrived since.
bool Waiting();
/// Live navigation status line ({"role":"nav"} lines; empty text clears it): "" when none.
/// `age_s` = seconds since it last changed or was refreshed.
std::string Nav(double* age_s = nullptr);
/// A nav status is showing (non-empty, updated within the last 30 s).
bool NavActive();
/// Seconds since the last message was sent or received (large when none).
double SecondsSinceActivity();

/// Banner popup ({"role":"popup","title":"Quest Completed","text":"Eileen the Crow","sub":"..."} lines).
/// Queued and shown one at a time for kPopupSeconds each; not part of the chat history.
struct Popup {
    std::string title, text, sub;
};
constexpr double kPopupSeconds = 6.0;
/// At least one popup is queued or showing (cheap; use to keep the overlay drawing).
bool PopupPending();
/// The popup to draw now, with seconds since it started showing. False when none.
bool CurrentPopup(Popup& out, double* age_s);

} // namespace BbChat
