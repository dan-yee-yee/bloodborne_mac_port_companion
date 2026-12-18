// SPDX-FileCopyrightText: Copyright 2026 dan-yee-yee
// SPDX-License-Identifier: GPL-2.0-or-later
#include "bbport_chat.h"

#include <sys/stat.h>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <mutex>
#include <string>
#include <thread>

namespace BbChat {

namespace {

constexpr size_t kMaxHistory = 60;
constexpr size_t kMaxLine = 4000; // bytes of one message either way

std::mutex mutex;
std::vector<Line> history;
bool streaming = false; // guarded by `mutex`; true = history.back() is a reply still growing ("assistant_partial")
std::deque<std::string> outgoing;
std::deque<const char*> voice_cmds; // guarded by `mutex`; "toggle"/"start"/"stop" not yet written to voice_cmd.jsonl
std::string voice_state; // guarded by `mutex`
std::atomic<int> voice_reports{0}; // "voice" lines received
std::atomic<int> voice_reports_at_click{0};
std::atomic<long long> voice_click_ms{-1};
std::string dir;
std::atomic<bool> enabled{false};
std::atomic<bool> waiting{false};
std::atomic<long long> last_activity_ms{-1};
std::string nav_text; // guarded by `mutex`
long long nav_ms = -1;
std::deque<Popup> popups; // guarded by `mutex`; front = showing now
long long popup_start_ms = -1;
constexpr size_t kMaxPopups = 8;

long long NowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

void AddLocked(bool user, std::string text) {
    history.push_back({user, std::move(text)});
    streaming = false;
    if (history.size() > kMaxHistory) {
        history.erase(history.begin());
    }
    last_activity_ms = NowMs();
}

void Add(bool user, std::string text) {
    std::scoped_lock lock{mutex};
    AddLocked(user, std::move(text));
}

std::string JsonEscape(const std::string& s) {
    std::string o;
    for (const unsigned char c : s) {
        switch (c) {
        case '"': o += "\\\""; break;
        case '\\': o += "\\\\"; break;
        case '\n': o += "\\n"; break;
        case '\r': o += "\\r"; break;
        case '\t': o += "\\t"; break;
        default:
            if (c < 0x20) {
                char b[8];
                std::snprintf(b, sizeof b, "\\u%04x", c);
                o += b;
            } else {
                o += char(c);
            }
        }
    }
    return o;
}

void AppendUtf8(std::string& o, unsigned cp) {
    if (cp < 0x80) {
        o += char(cp);
    } else if (cp < 0x800) {
        o += char(0xC0 | (cp >> 6));
        o += char(0x80 | (cp & 0x3F));
    } else {
        o += char(0xE0 | (cp >> 12));
        o += char(0x80 | ((cp >> 6) & 0x3F));
        o += char(0x80 | (cp & 0x3F));
    }
}

/// Value of the JSON string field `"key":"..."` in one line ("" when absent). Handles the
/// escapes json.dumps produces (including \uXXXX; surrogate pairs become U+FFFD).
std::string JsonString(const std::string& line, const char* key) {
    const std::string needle = std::string("\"") + key + "\"";
    size_t p = line.find(needle);
    if (p == std::string::npos) {
        return {};
    }
    p = line.find(':', p + needle.size());
    if (p == std::string::npos) {
        return {};
    }
    p = line.find('"', p);
    if (p == std::string::npos) {
        return {};
    }
    std::string out;
    for (++p; p < line.size() && line[p] != '"'; ++p) {
        char c = line[p];
        if (c != '\\' || p + 1 >= line.size()) {
            out += c;
            continue;
        }
        c = line[++p];
        switch (c) {
        case 'n': out += '\n'; break;
        case 't': out += '\t'; break;
        case 'r': out += '\r'; break;
        case 'b': case 'f': break;
        case 'u': {
            unsigned cp = 0;
            if (p + 4 < line.size() && std::sscanf(line.c_str() + p + 1, "%4x", &cp) == 1) {
                p += 4;
                AppendUtf8(out, cp >= 0xD800 && cp < 0xE000 ? 0xFFFD : cp);
            }
            break;
        }
        default: out += c; // \" \\ \/
        }
    }
    return out;
}

void Worker() {
    const std::string in_path = dir + "/chat_in.jsonl";
    const std::string out_path = dir + "/chat_out.jsonl";
    long offset = 0;
    {
        struct stat st {};
        if (stat(out_path.c_str(), &st) == 0) {
            offset = long(st.st_size); // replies from before this launch are not replayed
        }
    }
    std::string partial;
    for (;;) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        std::deque<std::string> send;
        std::deque<const char*> cmds;
        {
            std::scoped_lock lock{mutex};
            send.swap(outgoing);
            cmds.swap(voice_cmds);
        }
        if (!send.empty()) {
            if (FILE* f = std::fopen(in_path.c_str(), "ab")) {
                for (const std::string& t : send) {
                    std::fprintf(f, "{\"role\":\"user\",\"text\":\"%s\"}\n", JsonEscape(t).c_str());
                }
                std::fclose(f);
            } else {
                Add(false, "(chat: cannot write " + in_path + ")");
                waiting = false;
            }
        }
        if (!cmds.empty()) { // in order: a quick hold's start must precede its stop
            if (FILE* f = std::fopen((dir + "/voice_cmd.jsonl").c_str(), "ab")) {
                for (const char* c : cmds) {
                    std::fprintf(f, "{\"cmd\":\"%s\"}\n", c);
                }
                std::fclose(f);
            }
        }
        struct stat st {};
        if (stat(out_path.c_str(), &st) != 0) {
            continue;
        }
        if (long(st.st_size) < offset) {
            offset = 0; // file replaced
            partial.clear();
        }
        if (long(st.st_size) == offset) {
            continue;
        }
        if (FILE* f = std::fopen(out_path.c_str(), "rb")) {
            std::fseek(f, offset, SEEK_SET);
            char buf[4096];
            size_t n;
            while ((n = std::fread(buf, 1, sizeof buf, f)) > 0) {
                offset += long(n);
                partial.append(buf, n);
            }
            std::fclose(f);
            size_t nl;
            while ((nl = partial.find('\n')) != std::string::npos) {
                std::string line = partial.substr(0, nl);
                partial.erase(0, nl + 1);
                std::string text = JsonString(line, "text");
                if (text.size() > kMaxLine) {
                    text.resize(kMaxLine);
                }
                const std::string role = JsonString(line, "role");
                if (role == "nav") {
                    std::scoped_lock lock{mutex}; // live status: replaces itself, not in the history
                    nav_text = std::move(text);
                    nav_ms = NowMs();
                } else if (role == "voice") {
                    std::scoped_lock lock{mutex}; // button state: "" = idle
                    voice_state = std::move(text);
                    ++voice_reports;
                } else if (role == "user") {
                    if (!text.empty()) {
                        Add(true, std::move(text)); // a spoken message (voice process wrote it to chat_in itself)
                        waiting = true;
                    }
                } else if (role == "popup") {
                    if (!text.empty()) {
                        std::scoped_lock lock{mutex}; // banner: queued, not in the history
                        if (popups.size() < kMaxPopups) {
                            popups.push_back({JsonString(line, "title"), std::move(text),
                                              JsonString(line, "sub")});
                        }
                    }
                } else if (role == "assistant_partial") {
                    if (!text.empty()) { // streamed reply: grows in place until the final "assistant" line
                        std::scoped_lock lock{mutex};
                        if (streaming && !history.empty()) {
                            history.back().text = std::move(text);
                            last_activity_ms = NowMs();
                        } else {
                            AddLocked(false, std::move(text));
                        }
                        streaming = true;
                        waiting = false;
                    }
                } else if (!text.empty()) {
                    std::scoped_lock lock{mutex};
                    if (role == "assistant" && streaming && !history.empty()) {
                        history.back().text = std::move(text); // final text replaces the streamed line
                        last_activity_ms = NowMs();
                        streaming = false;
                    } else {
                        AddLocked(false, std::move(text));
                    }
                    waiting = false;
                }
            }
        }
    }
}

} // namespace

void Init() {
    static std::once_flag once;
    std::call_once(once, [] {
        const char* d = std::getenv("BB_CHAT_DIR");
        if (!d || !d[0]) {
            return;
        }
        dir = d;
        enabled = true;
        std::thread(Worker).detach();
    });
}

bool Enabled() {
    return enabled;
}

void Send(const std::string& text) {
    if (!enabled || text.empty()) {
        return;
    }
    std::string t = text.size() > kMaxLine ? text.substr(0, kMaxLine) : text;
    Add(true, t);
    {
        std::scoped_lock lock{mutex};
        outgoing.push_back(std::move(t));
    }
    waiting = true;
}

namespace {
void QueueVoice(const char* cmd) {
    if (!enabled) {
        return;
    }
    voice_reports_at_click = voice_reports.load();
    voice_click_ms = NowMs();
    std::scoped_lock lock{mutex};
    voice_cmds.push_back(cmd);
}
} // namespace

void VoiceToggle() {
    QueueVoice("toggle");
}

void VoiceStart() {
    QueueVoice("start");
}

void VoiceStop() {
    QueueVoice("stop");
}

bool VoiceNoAnswer() {
    const long long t = voice_click_ms;
    if (t < 0 || voice_reports != voice_reports_at_click) {
        return false;
    }
    const long long age = NowMs() - t;
    return age > 2000 && age < 10000;
}

std::string VoiceState() {
    std::scoped_lock lock{mutex};
    return voice_state;
}

void Snapshot(std::vector<Line>& out) {
    std::scoped_lock lock{mutex};
    out = history;
}

bool Waiting() {
    return waiting;
}

std::string Nav(double* age_s) {
    std::scoped_lock lock{mutex};
    if (age_s) {
        *age_s = nav_ms < 0 ? 1e9 : double(NowMs() - nav_ms) / 1000.0;
    }
    return nav_text;
}

bool NavActive() {
    double age = 0;
    return enabled && !Nav(&age).empty() && age < 30.0;
}

bool PopupPending() {
    if (!enabled) {
        return false;
    }
    std::scoped_lock lock{mutex};
    return !popups.empty();
}

bool CurrentPopup(Popup& out, double* age_s) {
    std::scoped_lock lock{mutex};
    const long long now = NowMs();
    if (!popups.empty() && popup_start_ms >= 0 && double(now - popup_start_ms) / 1000.0 >= kPopupSeconds) {
        popups.pop_front();
        popup_start_ms = -1;
    }
    if (popups.empty()) {
        return false;
    }
    if (popup_start_ms < 0) {
        popup_start_ms = now;
    }
    out = popups.front();
    if (age_s) {
        *age_s = double(now - popup_start_ms) / 1000.0;
    }
    return true;
}

double SecondsSinceActivity() {
    const long long t = last_activity_ms;
    return t < 0 ? 1e9 : double(NowMs() - t) / 1000.0;
}

} // namespace BbChat
