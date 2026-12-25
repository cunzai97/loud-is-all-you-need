#include "detail.hpp"
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

namespace ai_base {
namespace {
struct Fd {
    int value = -1;
    ~Fd() { close(); }
    void close() { if (value >= 0) { ::close(value); value = -1; } }
};
struct Child {
    pid_t pid;
    bool reaped = false;
    bool exited = false;
    bool finished = false;
    int status = 0;
    void kill_group() { if (reaped) return; ::kill(-pid, SIGKILL); ::kill(pid, SIGKILL); }
    void reap() {
        if (reaped) return;
        pid_t n;
        do { n = ::waitpid(pid, &status, 0); } while (n < 0 && errno == EINTR);
        reaped = n == pid || (n < 0 && errno == ECHILD);
    }
    ~Child() { if (!finished) { kill_group(); reap(); } }
};
void nonblocking(int fd) {
    int flags = ::fcntl(fd, F_GETFL);
    if (flags < 0 || ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) < 0) throw std::runtime_error("cannot set nonblocking IO");
}
}
ToolResult run_process(const fs::path& executable, const std::string& input,
                       const ToolContext& context, bool shell) {
    using namespace extension_detail;
    Output collected{context};
    std::string& output = collected.text;
    bool spawned = false;
    auto error_code = [](const std::string& error) {
        return error.find("cancelled") != std::string::npos ? 130 :
            (error.find("timed out") != std::string::npos || error.find("deadline") != std::string::npos) ? 124 : 1;
    };
    try {
        context.check();
        if (context.timeout_seconds < 1) throw std::runtime_error("timeout_seconds must be positive");
        if (input.size() > 8 * 1024 * 1024) throw std::runtime_error("process input exceeds 8 MiB");
        // Resolve before chdir: direct execution, no PATH lookup and no argument interpolation.
        const std::string command = shell ? "/bin/sh" : fs::absolute(executable).string();
        const std::string cwd = fs::absolute(context.cwd).string();
        if (command.find('\0') != std::string::npos || cwd.find('\0') != std::string::npos ||
            (shell && input.find('\0') != std::string::npos)) throw std::runtime_error("NUL in process path or shell command");
        // Pin a direct executable's identity before spawning. Packages pass an
        // already safely opened /proc/self/fd path; opening it duplicates that identity.
        Fd executable_fd;
        std::string exec_path = command;
        if (!shell) {
            executable_fd.value = ::open(command.c_str(), O_PATH | O_CLOEXEC);
            struct stat status{};
            if (executable_fd.value < 0 || ::fstat(executable_fd.value, &status) < 0 || !S_ISREG(status.st_mode)) {
                const bool truncated = append_diagnostic(output, "Error: executable is unavailable or not a regular file", context.max_total_output_bytes);
                return {output, true, 127, truncated, {}, false};
            }
            if (executable_fd.value <= STDERR_FILENO) {
                int duplicate = ::fcntl(executable_fd.value, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
                if (duplicate < 0) throw std::runtime_error("cannot pin executable descriptor");
                executable_fd.close(); executable_fd.value = duplicate;
            }
            exec_path = "/proc/self/fd/" + std::to_string(executable_fd.value);
        }
        const char* direct_argv[] = {command.c_str(), nullptr};
        const char* shell_argv[] = {"sh", "-c", input.c_str(), nullptr};
        int in[2], out[2];
        // A socket pair gives stdin pipe semantics plus per-write MSG_NOSIGNAL.
        // Never change the embedding application's process-wide SIGPIPE disposition.
        if (::socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, in) < 0) throw std::runtime_error("cannot create stdin channel");
        Fd parent_in{in[0]}, child_in{in[1]};
        if (::pipe2(out, O_CLOEXEC) < 0) throw std::runtime_error("cannot create output pipe");
        Fd parent_out{out[0]}, child_out{out[1]};
        // Keep IPC descriptors above stdio even if the host closed stdin/stdout.
        for (Fd* f : {&parent_in, &child_in, &parent_out, &child_out}) {
            if (f->value <= STDERR_FILENO) {
                int replacement = ::fcntl(f->value, F_DUPFD_CLOEXEC, STDERR_FILENO + 1);
                if (replacement < 0) throw std::runtime_error("cannot duplicate IPC descriptor");
                f->close(); f->value = replacement;
            }
        }
        context.check();
        struct sigaction child_policy{};
        if (::sigaction(SIGCHLD, nullptr, &child_policy) < 0) throw std::runtime_error("cannot inspect host SIGCHLD policy");
        if (child_policy.sa_handler == SIG_IGN || (child_policy.sa_flags & SA_NOCLDWAIT))
            throw std::runtime_error("process executor requires child ownership; host auto-reaping SIGCHLD policy is unsupported");
        pid_t pid = ::fork();
        if (pid < 0) throw std::runtime_error("fork failed");
        if (pid == 0) {
            // Only async-signal-safe operations between fork and exec.
            if (::setpgid(0, 0) < 0 || ::chdir(cwd.c_str()) < 0 ||
                ::dup2(child_in.value, STDIN_FILENO) < 0 ||
                ::dup2(child_out.value, STDOUT_FILENO) < 0 || ::dup2(child_out.value, STDERR_FILENO) < 0) {
                const char error[] = "process setup failed\n";
                ::write(child_out.value, error, sizeof(error) - 1); ::_exit(126);
            }
            ::close(parent_in.value); ::close(child_in.value);
            ::close(parent_out.value); ::close(child_out.value);
            // Scripts need their pinned descriptor available to the interpreter.
            // Clear CLOEXEC only in this child, never on the host's descriptor.
            if (!shell && ::fcntl(executable_fd.value, F_SETFD, 0) < 0) ::_exit(126);
            ::execv(exec_path.c_str(), const_cast<char* const*>(shell ? shell_argv : direct_argv));
            const char error[] = "exec failed\n";
            ::write(STDERR_FILENO, error, sizeof(error) - 1); ::_exit(127);
        }
        Child child{pid};
        spawned = true;
        ::setpgid(pid, pid); // child also sets it, closing the cancellation race
        child_in.close(); child_out.close();
        nonblocking(parent_in.value); nonblocking(parent_out.value);
        size_t written = 0;
        if (shell || input.empty()) parent_in.close();
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(context.timeout_seconds);
        std::string failure;
        // Full collection and inline streaming have independent budgets. Exactly
        // hitting a budget is valid; only observing another byte is overflow.
        const size_t data_limit = context.max_total_output_bytes;
        while (!child.exited || parent_out.value >= 0) {
            context.check();
            if (std::chrono::steady_clock::now() >= deadline) { failure = "process timed out"; break; }
            if (!child.exited) {
                siginfo_t info{};
                int n = ::waitid(P_PID, static_cast<id_t>(pid), &info, WEXITED | WNOHANG | WNOWAIT);
                if (n == 0 && info.si_pid == pid) { child.exited = true; parent_in.close(); }
                else if (n < 0 && errno != EINTR) {
                    if (errno == ECHILD) child.reaped = true; // identity lost: never kill a recycled numeric PID/PGID
                    throw std::runtime_error("waitid failed; host must not reap executor children");
                }
            }
            // Keep the exited leader unreaped until all output/cleanup is complete.
            // Its reserved PID also prevents PGID reuse while a descendant holds stdout.
            if (child.exited && parent_out.value < 0) break;
            pollfd fds[2] = {{parent_in.value, POLLOUT, 0}, {parent_out.value, POLLIN, 0}};
            int ready = ::poll(fds, 2, 25);
            if (ready < 0) { if (errno == EINTR) continue; throw std::runtime_error("poll failed"); }
            if (parent_in.value >= 0 && fds[0].revents) {
                if (fds[0].revents & POLLOUT) {
                    ssize_t n = ::send(parent_in.value, input.data() + written,
                        std::min<size_t>(16384, input.size() - written), MSG_NOSIGNAL);
                    if (n > 0) written += static_cast<size_t>(n);
                    else if (n < 0 && errno != EAGAIN && errno != EINTR && errno != EPIPE && errno != ECONNRESET)
                        throw std::runtime_error("process stdin write failed");
                    else if (n < 0 && (errno == EPIPE || errno == ECONNRESET)) parent_in.close();
                    if (written == input.size()) parent_in.close();
                }
                if (fds[0].revents & (POLLERR | POLLHUP | POLLNVAL)) parent_in.close();
            }
            if (parent_out.value >= 0 && fds[1].revents) {
                if (fds[1].revents & POLLNVAL) throw std::runtime_error("invalid process output descriptor");
                // Bounded reads per iteration keep timeout/cancellation responsive for noisy children.
                for (int reads = 0; reads < 8; ++reads) {
                    context.check();
                    if (std::chrono::steady_clock::now() >= deadline) { failure = "process timed out"; break; }
                    char buffer[4096]; ssize_t n = ::read(parent_out.value, buffer, sizeof(buffer));
                    if (n == 0) { parent_out.close(); break; }
                    if (n < 0) {
                        if (errno == EINTR) continue;
                        if (errno == EAGAIN) break;
                        throw std::runtime_error("process output read failed");
                    }
                    size_t take = std::min(static_cast<size_t>(n), data_limit - std::min(output.size(), data_limit));
                    std::string delta(buffer, take); output += delta;
                    if (take != static_cast<size_t>(n)) {
                        collected.truncated = true;
                        failure = "process output exceeded configured total limit (" + std::to_string(data_limit) + " bytes)";
                    }
                    collected.stream(delta);
                    if (!failure.empty()) break;
                }
            }
            if (!failure.empty()) break;
        }
        if (!failure.empty()) {
            child.kill_group(); parent_in.close(); parent_out.close(); child.reap(); child.finished = true;
            std::string notice = "\nError: " + failure + "\n";
            collected.truncated = append_diagnostic(output, notice, data_limit) || collected.truncated;
            return {output, true, error_code(failure), collected.truncated, {}, context.side_effects};
        }
        child.reap(); child.finished = true;
        int code = WIFEXITED(child.status) ? WEXITSTATUS(child.status) : WIFSIGNALED(child.status) ? 128 + WTERMSIG(child.status) : 1;
        return {output, code != 0, code, collected.truncated, {}, context.side_effects && WIFSIGNALED(child.status)};
    } catch (const std::exception& e) {
        // Child/Fd RAII also handles exceptions raised by client callbacks. Once
        // spawned, cancellation/timeout/callback failure may follow side effects.
        std::string error = std::string("\nError: ") + e.what();
        collected.truncated = append_diagnostic(output, error, context.max_total_output_bytes) || collected.truncated;
        return {output, true, error_code(error), collected.truncated, {}, spawned && context.side_effects};
    } catch (...) {
        collected.truncated = append_diagnostic(output, "\nError: process callback failed", context.max_total_output_bytes) || collected.truncated;
        return {output, true, 1, collected.truncated, {}, spawned && context.side_effects};
    }
}
} // namespace ai_base
