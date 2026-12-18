/* dirent_win.c - Win32 implementation of tests/windows/compat/dirent.h (what it
 * provides and why is described there). Compiled and linked next to the
 * unchanged src/scan.c by tests/windows/run_windows.ps1. Reads directories and
 * file attributes only. */
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <stdlib.h>
#include <string.h>

#include "dirent.h"

struct fz_win_dir {
    HANDLE h;
    WIN32_FIND_DATAA fd;
    int pending; /* fd holds the first entry, not yet returned by readdir */
    struct dirent e;
};

DIR *opendir(const char *path)
{
    const size_t n = strlen(path);
    char *pattern = malloc(n + 3);
    DIR *d = calloc(1, sizeof *d);
    if (!pattern || !d) {
        free(pattern);
        free(d);
        return NULL;
    }
    memcpy(pattern, path, n);
    size_t k = n;
    if (k && path[k - 1] != '/' && path[k - 1] != '\\' && path[k - 1] != ':')
        pattern[k++] = '/';
    pattern[k++] = '*';
    pattern[k] = 0;
    d->h = FindFirstFileA(pattern, &d->fd);
    free(pattern);
    if (d->h == INVALID_HANDLE_VALUE) {
        free(d);
        return NULL;
    }
    d->pending = 1;
    return d;
}

struct dirent *readdir(DIR *d)
{
    if (!d->pending && !FindNextFileA(d->h, &d->fd))
        return NULL;
    d->pending = 0;
    memcpy(d->e.d_name, d->fd.cFileName, sizeof d->e.d_name);
    d->e.d_name[sizeof d->e.d_name - 1] = 0;
    return &d->e;
}

int closedir(DIR *d)
{
    FindClose(d->h);
    free(d);
    return 0;
}

/* stat() of the C library gives the type of what a link points to. POSIX lstat
 * describes the link itself, which is neither a directory nor a regular file. */
int lstat(const char *path, struct stat *sb)
{
    if (stat(path, sb) != 0)
        return -1;
    const DWORD a = GetFileAttributesA(path);
    if (a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_REPARSE_POINT)) {
        WIN32_FIND_DATAA fd;
        const HANDLE h = FindFirstFileA(path, &fd);
        if (h != INVALID_HANDLE_VALUE) {
            FindClose(h);
            if (IsReparseTagNameSurrogate(fd.dwReserved0)) /* symbolic link or junction, not a cloud placeholder */
                sb->st_mode = 0;
        }
    }
    return 0;
}
