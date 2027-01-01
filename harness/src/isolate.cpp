#include "isolate.h"

#include <cerrno>
#include <csignal>
#include <cstring>
#include <ctime>

#include <poll.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

namespace vharness {
namespace {

bool write_full(int fd, const void *data, size_t len) {
  const char *p = static_cast<const char *>(data);
  size_t sent = 0;
  while (sent < len) {
    ssize_t n = write(fd, p + sent, len - sent);
    if (n <= 0) return false;
    sent += size_t(n);
  }
  return true;
}

bool read_full(int fd, void *data, size_t len) {
  char *p = static_cast<char *>(data);
  size_t got = 0;
  while (got < len) {
    ssize_t n = read(fd, p + got, len - got);
    if (n <= 0) return false;
    got += size_t(n);
  }
  return true;
}

// Child: serve calls until the parent closes the socket.
[[noreturn]] void child_loop(int fd, vein_entry_fn entry) {
  for (;;) {
    vein_call args;
    if (!read_full(fd, &args, sizeof(args))) _exit(0);
    entry(&args);
    const char done = 'D';
    if (!write_full(fd, &done, 1)) _exit(0);
  }
}

}  // namespace

const char *child_exit_name(ChildExit e) {
  switch (e) {
    case ChildExit::Normal: return "ok";
    case ChildExit::ExitedNonZero: return "nonzero_exit";
    case ChildExit::Signalled: return "signal";
    case ChildExit::Timeout: return "timeout";
    case ChildExit::ForkFailed: return "fork_failed";
  }
  return "unknown";
}

bool IsolatedWorker::spawn(std::string &err) {
  stop();
  int fds[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) != 0) {
    err = std::string("socketpair: ") + std::strerror(errno);
    return false;
  }
  pid_t pid = fork();
  if (pid < 0) {
    err = std::string("fork: ") + std::strerror(errno);
    close(fds[0]);
    close(fds[1]);
    return false;
  }
  if (pid == 0) {
    close(fds[0]);
    child_loop(fds[1], entry_);
  }
  close(fds[1]);
  pid_ = pid;
  sock_ = fds[0];
  return true;
}

bool IsolatedWorker::start(vein_entry_fn entry, std::string &err) {
  entry_ = entry;
  if (!entry_) {
    err = "no entry point";
    return false;
  }
  return spawn(err);
}

void IsolatedWorker::stop() {
  if (sock_ >= 0) {
    close(sock_);
    sock_ = -1;
  }
  if (pid_ > 0) {
    int status = 0;
    // Closing the socket makes a healthy worker exit; a spinning candidate is
    // killed. Either way the shell is not left with a zombie.
    for (int i = 0; i < 200; ++i) {
      pid_t r = waitpid(pid_, &status, WNOHANG);
      if (r == pid_ || (r < 0 && errno != EINTR)) break;
      struct timespec nap = {0, 1000 * 1000};
      nanosleep(&nap, nullptr);
    }
    if (waitpid(pid_, &status, WNOHANG) == 0) {
      kill(pid_, SIGKILL);
      waitpid(pid_, &status, 0);
    }
    pid_ = -1;
  }
}

bool IsolatedWorker::configure(size_t max_a, size_t max_b, size_t max_out,
                                std::string &err) {
  stop();
  // The +4 leaves room for the unaligned-pointer offsets the harness applies.
  if (max_a > 0 && !arena_a_.allocate_shared(max_a + 4, 0, err)) return false;
  if (max_b > 0 && !arena_b_.allocate_shared(max_b + 4, 0, err)) return false;
  if (max_out > 0 && !arena_out_.allocate_shared(max_out + 4, 0, err)) return false;
  a_cap_ = max_a ? max_a + 4 : 0;
  b_cap_ = max_b ? max_b + 4 : 0;
  out_cap_ = max_out ? max_out + 4 : 0;
  return true;
}

ChildRun IsolatedWorker::harvest(int status) {
  ChildRun out;
  if (WIFEXITED(status)) {
    out.code = WEXITSTATUS(status);
    if (out.code == 0) {
      out.exit = ChildExit::ExitedNonZero;  // worker quit without answering
      out.detail = "worker exited before reporting the call";
      return out;
    }
    out.exit = ChildExit::ExitedNonZero;
    out.detail = "candidate exited with status " + std::to_string(out.code);
    return out;
  }
  if (WIFSIGNALED(status)) {
    out.code = WTERMSIG(status);
    out.exit = ChildExit::Signalled;
    out.detail = "candidate died from signal " + std::to_string(out.code);
    return out;
  }
  out.exit = ChildExit::ForkFailed;
  out.detail = "worker ended in an unknown state";
  return out;
}

ChildRun IsolatedWorker::call(const vein_call &args, int timeout_ms) {
  ChildRun out;
  if (!alive()) {
    std::string err;
    if (!spawn(err)) {
      out.exit = ChildExit::ForkFailed;
      out.detail = err;
      return out;
    }
  }
  if (!write_full(sock_, &args, sizeof(args))) {
    int status = 0;
    pid_t r = waitpid(pid_, &status, 0);
    if (r == pid_) out = harvest(status);
    else out.detail = "worker channel closed";
    stop();
    return out;
  }
  struct pollfd pfd;
  pfd.fd = sock_;
  pfd.events = POLLIN;
  pfd.revents = 0;
  const int ready = poll(&pfd, 1, timeout_ms > 0 ? timeout_ms : -1);
  if (ready == 0) {
    kill(pid_, SIGKILL);
    int status = 0;
    waitpid(pid_, &status, 0);
    stop();
    out.exit = ChildExit::Timeout;
    out.code = SIGKILL;
    out.detail = "candidate exceeded " + std::to_string(timeout_ms) + " ms";
    return out;
  }
  if (ready < 0) {
    if (errno == EINTR) {
      out.exit = ChildExit::ForkFailed;
      out.detail = "poll interrupted";
      return out;
    }
    out.exit = ChildExit::ForkFailed;
    out.detail = std::string("poll: ") + std::strerror(errno);
    return out;
  }
  char done = 0;
  const ssize_t n = read(sock_, &done, 1);
  if (n == 1 && done == 'D') {
    out.exit = ChildExit::Normal;
    return out;
  }
  int status = 0;
  pid_t r = waitpid(pid_, &status, 0);
  if (r == pid_) out = harvest(status);
  else out.detail = "candidate closed the worker channel";
  stop();
  return out;
}

}  // namespace vharness
