// t10_bt_preload.c 鈥?LD_PRELOAD native-backtrace-on-fault helper (no gdb on the pod).
// Prints the native backtrace of the faulting thread on SIGBUS/SIGSEGV/SIGABRT/SIGFPE, then re-raises with the default action.
// Build: gcc -O0 -g -shared -fPIC -o /tmp/libt10bt.so t10_bt_preload.c
#define _GNU_SOURCE
#include <execinfo.h>
#include <signal.h>
#include <unistd.h>
#include <string.h>
#include <stdio.h>
#include <stdlib.h>

static void handler(int sig) {
    void *bt[200];
    int n = backtrace(bt, 200);
    char msg[128];
    int len = snprintf(msg, sizeof msg, "\n*** t10bt: signal %d (%s), native backtrace of the faulting thread, %d frames ***\n",
                       sig, strsignal(sig), n);
    write(2, msg, len);
    backtrace_symbols_fd(bt, n, 2);
    write(2, "*** t10bt: end ***\n", 20);
    signal(sig, SIG_DFL);
    raise(sig);
}

__attribute__((constructor)) static void init(void) {
    signal(SIGBUS, handler);
    signal(SIGSEGV, handler);
    signal(SIGABRT, handler);
    signal(SIGFPE, handler);
}
