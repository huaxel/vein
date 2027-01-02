#include "proc.h"

#include <cerrno>
#include <csignal>
#include <cstring>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

namespace vharness {

int run_capture(const std::vector<std::string> &argv, int timeout_seconds,
                std::string &output, std::string &err) {
  return run_capture_env(argv, {}, timeout_seconds, output, err);
}

int run_capture_env(const std::vector<std::string> &argv,
                    const std::vector<std::string> &env, int timeout_seconds,
                    std::string &output, std::string &err) {
  output.clear();
  err.clear();
  if (argv.empty()) {
    err = "empty command";
    return -1;
  }
  int fds[2];
  if (pipe(fds) != 0) {
    err = std::string("pipe: ") + std::strerror(errno);
    return -1;
  }
  pid_t pid = fork();
  if (pid < 0) {
    err = std::string("fork: ") + std::strerror(errno);
    close(fds[0]);
    close(fds[1]);
    return -1;
  }
  if (pid == 0) {
    setpgid(0, 0);
    dup2(fds[1], STDOUT_FILENO);
    dup2(fds[1], STDERR_FILENO);
    close(fds[0]);
    close(fds[1]);
    for (const std::string &kv : env) {
      const size_t eq = kv.find('=');
      if (eq == std::string::npos) continue;
      setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
    }
    std::vector<char *> args;
    args.reserve(argv.size() + 1);
    for (const auto &a : argv) args.push_back(const_cast<char *>(a.c_str()));
    args.push_back(nullptr);
    execvp(args[0], args.data());
    _exit(127);
  }
  setpgid(pid, pid);
  close(fds[1]);
  fcntl(fds[0], F_SETFL, O_NONBLOCK);

  bool timed_out = false;
  int status = 0;
  const long long deadline_ns =
      (long long)time(nullptr) * 1000000000LL +
      (long long)timeout_seconds * 1000000000LL;
  while (true) {
    char buf[4096];
    ssize_t n;
    while ((n = read(fds[0], buf, sizeof(buf))) > 0) output.append(buf, size_t(n));
    pid_t r = waitpid(pid, &status, WNOHANG);
    if (r == pid) break;
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    long long now_ns = (long long)now.tv_sec * 1000000000LL + now.tv_nsec;
    if (now_ns > deadline_ns) {
      timed_out = true;
      kill(-pid, SIGKILL);
      kill(pid, SIGKILL);
      waitpid(pid, &status, 0);
      break;
    }
    struct timespec ts = {0, 2 * 1000 * 1000};
    nanosleep(&ts, nullptr);
  }
  char buf[4096];
  ssize_t n;
  while ((n = read(fds[0], buf, sizeof(buf))) > 0) output.append(buf, size_t(n));
  close(fds[0]);
  if (timed_out) {
    err = "command timed out after " + std::to_string(timeout_seconds) + "s";
    return -1;
  }
  if (WIFEXITED(status)) return WEXITSTATUS(status);
  if (WIFSIGNALED(status)) {
    err = "command died from signal " + std::to_string(WTERMSIG(status));
    return -1;
  }
  return -1;
}

}  // namespace vharness
