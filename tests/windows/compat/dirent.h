/* dirent.h - the POSIX directory functions that src/scan.c uses, for building
 * fusec with the Microsoft C compiler (tests/windows/run_windows.ps1).
 *
 * src/scan.c walks a directory with opendir/readdir/closedir and tells files
 * from directories with lstat and S_ISDIR/S_ISREG. The C library of that
 * compiler has none of them. This header declares them and
 * tests/windows/compat/dirent_win.c implements them with the Win32 directory
 * functions. The directory of this file goes first on the include path (/I),
 * so src/scan.c is compiled unchanged.
 *
 * Only what src/scan.c uses is provided: the name of a directory entry, and the
 * file type from lstat. As with POSIX lstat, a symbolic link or a junction is
 * reported as neither a directory nor a regular file, so a directory walk does
 * not follow it. Names go through the narrow (code page) Win32 functions, so a
 * name that the active code page cannot represent is not found.
 */
#ifndef FZ_WIN_DIRENT_H
#define FZ_WIN_DIRENT_H

#include <sys/types.h>
#include <sys/stat.h>

struct dirent {
    char d_name[260];
};
typedef struct fz_win_dir DIR;

DIR *opendir(const char *path);
struct dirent *readdir(DIR *d);
int closedir(DIR *d);
int lstat(const char *path, struct stat *sb);

#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif

#endif
