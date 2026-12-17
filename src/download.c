/*
 * MODULE:     libsam3cl
 * AUTHOR(S):  Yann Chemin
 * PURPOSE:    Download of missing checkpoints with libcurl: resumable,
 *             size-checked, atomic and safe against concurrent runs.
 *
 * SPDX-License-Identifier: Unlicense
 */

#include <errno.h>
#include <fcntl.h>
#include <stdio.h>
#include <string.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

#include <curl/curl.h>

#include "compat.h"

#include "download.h"
#include "progress.h"
#include "sam3cl.h"

static long long file_size(const char *path)
{
    struct stat st;

    return stat(path, &st) == 0 && S_ISREG(st.st_mode) ? (long long)st.st_size
                                                       : -1;
}

/* mkdir -p of the folder holding path. */
static void make_parent(const char *path)
{
    char *dir = sc_strdup(path), *p;

    if ((p = strrchr(dir, '/')))
        *p = '\0';
    else {
        free(dir);
        return;
    }
    for (p = dir + 1; *p; p++) {
        if (*p != '/')
            continue;
        *p = '\0';
        if (mkdir(dir, 0777) != 0 && errno != EEXIST)
            sc_fatal(_("Unable to create folder <%s>: %s"), dir,
                     strerror(errno));
        *p = '/';
    }
    if (mkdir(dir, 0777) != 0 && errno != EEXIST)
        sc_fatal(_("Unable to create folder <%s>: %s"), dir, strerror(errno));
    free(dir);
}

struct progress {
    long long offset, total; /* Bytes already on disk, expected size. */
};

static int on_progress(void *data, curl_off_t dltotal, curl_off_t dlnow,
                       curl_off_t ultotal, curl_off_t ulnow)
{
    const struct progress *p = data;
    long long total = p->total ? p->total : p->offset + dltotal;

    (void)ultotal;
    (void)ulnow;
    if (total > 0)
        progress_raw((double)(p->offset + dlnow) / total, "downloading");
    return 0;
}

/* The part of download_file() run while holding the lock. */
static void download_locked(const char *url, const char *path, long long size,
                            const char *header, const char *part,
                            FILE *volatile *fpp)
{
    struct curl_slist *headers = NULL;
    long status = 0;
    char err[CURL_ERROR_SIZE];
    struct progress prog;
    long long have;
    CURL *curl;
    CURLcode rc;
    FILE *fp;

    have = file_size(part);
    if (have < 0 || (size && have >= size))
        have = 0;
    fp = *fpp = fopen(part, have ? "ab" : "wb");
    if (!fp)
        sc_fatal(_("Unable to write <%s>: %s"), part, strerror(errno));

    if (have)
        sc_message(_("Resuming download of <%s> at %lld MiB..."), url,
                   have >> 20);
    else if (size)
        sc_message(_("Downloading <%s> (%lld MiB) to <%s>..."), url, size >> 20,
                   path);
    else
        sc_message(_("Downloading <%s> to <%s>..."), url, path);

    curl_global_init(CURL_GLOBAL_DEFAULT);
    curl = curl_easy_init();
    if (!curl)
        sc_fatal(_("Unable to initialize libcurl"));
    prog.offset = have;
    prog.total = size;
    err[0] = '\0';
    curl_easy_setopt(curl, CURLOPT_URL, url);
    curl_easy_setopt(curl, CURLOPT_WRITEDATA, fp);
    curl_easy_setopt(curl, CURLOPT_FOLLOWLOCATION, 1L);
    curl_easy_setopt(curl, CURLOPT_FAILONERROR, 1L);
    curl_easy_setopt(curl, CURLOPT_ERRORBUFFER, err);
    curl_easy_setopt(curl, CURLOPT_USERAGENT, "libsam3cl/" SAM3CL_VERSION);
    curl_easy_setopt(curl, CURLOPT_RESUME_FROM_LARGE, (curl_off_t)have);
    /* Give up on a stalled transfer: below 1 KiB/s for a minute. */
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_LIMIT, 1024L);
    curl_easy_setopt(curl, CURLOPT_LOW_SPEED_TIME, 60L);
    curl_easy_setopt(curl, CURLOPT_NOPROGRESS, 0L);
    curl_easy_setopt(curl, CURLOPT_XFERINFOFUNCTION, on_progress);
    curl_easy_setopt(curl, CURLOPT_XFERINFODATA, &prog);
    if (header) {
        headers = curl_slist_append(headers, header);
        curl_easy_setopt(curl, CURLOPT_HTTPHEADER, headers);
    }
    rc = curl_easy_perform(curl);
    curl_easy_getinfo(curl, CURLINFO_RESPONSE_CODE, &status);
    curl_easy_cleanup(curl);
    curl_slist_free_all(headers);
    curl_global_cleanup();
    *fpp = NULL;
    if (fclose(fp) != 0 && rc == CURLE_OK)
        sc_fatal(_("Unable to write <%s>: %s"), part, strerror(errno));
    if (rc == CURLE_RANGE_ERROR)
        unlink(part); /* The server cannot resume: start over next time. */
    if (rc != CURLE_OK && (status == 401 || status == 403))
        sc_fatal(_("Access to <%s> was refused (HTTP %ld): the model "
                   "is gated; check that access was granted to the "
                   "account of the access token"),
                 url, status);
    if (rc != CURLE_OK)
        sc_fatal(_("Download of <%s> failed: %s (partial file kept in "
                   "<%s>, the next run resumes it)"),
                 url, err[0] ? err : curl_easy_strerror(rc), part);
    progress_raw(1.0, "downloading");

    have = file_size(part);
    if (size && have != size) {
        unlink(part);
        sc_fatal(_("Download of <%s> has %lld bytes instead of %lld; "
                   "removed"),
                 url, have, size);
    }
    if (rename(part, path) != 0)
        sc_fatal(_("Unable to rename <%s> to <%s>: %s"), part, path,
                 strerror(errno));
    sc_message(_("Checkpoint saved as <%s>"), path);
}

void download_file(const char *url, const char *path, long long size,
                   const char *header)
{
    char *part, *lock, msg[1024];
    FILE *volatile fp = NULL;
    struct sc_frame fr;
    int lfd;

    if (file_size(path) >= 0 && (size == 0 || file_size(path) == size))
        return;

    make_parent(path);
    sc_asprintf(&part, "%s.part", path);
    sc_asprintf(&lock, "%s.lock", path);

    lfd = open(lock, O_RDWR | O_CREAT, 0666);
    if (lfd < 0)
        sc_fatal(_("Unable to write in the folder of <%s>: %s"), path,
                 strerror(errno));
    if (flock(lfd, LOCK_EX | LOCK_NB) != 0) {
        sc_message(_("Waiting for another process downloading <%s>..."), path);
        if (flock(lfd, LOCK_EX) != 0) {
            close(lfd);
            sc_fatal(_("Unable to lock <%s>: %s"), lock, strerror(errno));
        }
    }
    /* Another process may have completed it meanwhile. */
    if (file_size(path) >= 0 && (size == 0 || file_size(path) == size)) {
        close(lfd);
        free(part);
        free(lock);
        return;
    }

    /* Release the lock and the partial file on any error, then pass the
     * error on: a library keeps running after a failed download. */
    sc_enter(&fr, sc_ctx(), msg, sizeof(msg));
    if (setjmp(fr.jb)) {
        sc_leave(&fr);
        if (fp)
            fclose(fp);
        unlink(lock);
        close(lfd);
        free(part);
        free(lock);
        sc_fatal("%s", msg);
    }
    download_locked(url, path, size, header, part, &fp);
    sc_leave(&fr);
    unlink(lock);
    close(lfd);
    free(part);
    free(lock);
}
