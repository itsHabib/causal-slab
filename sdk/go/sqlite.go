//go:build cgo

package ecs

/*
#cgo LDFLAGS: -lsqlite3
#include <sqlite3.h>
#include <stdlib.h>

static int bind_copy(sqlite3_stmt *stmt, int col, const char *text) {
    return sqlite3_bind_text(stmt, col, text, -1, SQLITE_TRANSIENT);
}

static int no_checkpoint_on_close(sqlite3 *db) {
    return sqlite3_db_config(db, SQLITE_DBCONFIG_NO_CKPT_ON_CLOSE, 1, NULL);
}
*/
import "C"

import (
	"errors"
	"fmt"
	"os"
	"time"
	"unsafe"
)

// Each Slab serializes access to its own connection. SQLite serializes
// compare-and-append across independent handles and processes.
type sqliteJournal struct {
	db      *C.sqlite3
	session string
}

func openBackend(path, session string) (journal, error) {
	// Pass a filesystem path, never a SQLite URI with connection options.
	// Use restrictive create permissions where supported. Never open and
	// close a raw descriptor for an existing DB: that can release SQLite locks.
	file, err := os.OpenFile(path, os.O_CREATE|os.O_EXCL|os.O_RDWR, 0600)
	if err == nil {
		if err = file.Close(); err != nil {
			return nil, err
		}
	} else if !errors.Is(err, os.ErrExist) {
		return nil, err
	}
	name := C.CString(path)
	defer C.free(unsafe.Pointer(name))
	j := &sqliteJournal{session: session}
	rc := C.sqlite3_open_v2(name, &j.db, C.SQLITE_OPEN_READWRITE|C.SQLITE_OPEN_FULLMUTEX, nil)
	if rc != C.SQLITE_OK {
		return nil, errors.Join(j.failure("open"), j.close())
	}
	if err := j.configure(); err != nil {
		// Let SQLite identify its own databases first. Opening and closing
		// an extra descriptor on a live database could drop POSIX locks.
		if C.sqlite3_errcode(j.db) == C.SQLITE_NOTADB {
			if closeErr := j.close(); closeErr != nil {
				return nil, errors.Join(err, closeErr)
			}
			return openFileJournal(path, session, false)
		}
		return nil, errors.Join(err, j.close())
	}
	return j, nil
}

func (j *sqliteJournal) configure() error {
	if C.sqlite3_busy_timeout(j.db, 5000) != C.SQLITE_OK {
		return j.failure("busy timeout")
	}
	// Two creators can try to upgrade a shared lock at the same time.
	// SQLite may return BUSY immediately in that case, bypassing its timeout.
	deadline := time.Now().Add(5 * time.Second)
	for {
		mode, err := j.wal()
		if err == nil {
			if mode != "wal" {
				return fmt.Errorf("ecs: SQLite WAL unavailable (mode %q)", mode)
			}
			break
		}
		if C.sqlite3_errcode(j.db) != C.SQLITE_BUSY || time.Now().After(deadline) {
			return err
		}
		time.Sleep(10 * time.Millisecond)
	}
	return j.exec(`PRAGMA synchronous=FULL;
		CREATE TABLE IF NOT EXISTS slab_journal(
			session TEXT NOT NULL, revision INTEGER NOT NULL,
			snapshot TEXT NOT NULL, sha256 TEXT NOT NULL,
			PRIMARY KEY(session,revision)
		) WITHOUT ROWID`)
}

func (j *sqliteJournal) wal() (string, error) {
	stmt, err := j.prepare("PRAGMA journal_mode=WAL")
	if err != nil {
		return "", err
	}
	defer C.sqlite3_finalize(stmt)
	if C.sqlite3_step(stmt) != C.SQLITE_ROW {
		return "", j.failure("enable WAL")
	}
	return column(stmt, 0), nil
}

func (j *sqliteJournal) failure(operation string) error {
	return fmt.Errorf("ecs: SQLite %s: %s", operation, C.GoString(C.sqlite3_errmsg(j.db)))
}

func (j *sqliteJournal) close() error {
	if C.sqlite3_close(j.db) != C.SQLITE_OK {
		return j.failure("close")
	}
	return nil
}

// Only constant SQL is passed to exec and prepare. Snapshots are bound.
func (j *sqliteJournal) exec(sql string) error {
	query := C.CString(sql)
	defer C.free(unsafe.Pointer(query))
	if C.sqlite3_exec(j.db, query, nil, nil, nil) != C.SQLITE_OK {
		return j.failure("execute")
	}
	return nil
}

func (j *sqliteJournal) prepare(sql string) (*C.sqlite3_stmt, error) {
	query := C.CString(sql)
	defer C.free(unsafe.Pointer(query))
	var stmt *C.sqlite3_stmt
	if C.sqlite3_prepare_v2(j.db, query, -1, &stmt, nil) != C.SQLITE_OK {
		return nil, j.failure("prepare")
	}
	return stmt, nil
}

func column(stmt *C.sqlite3_stmt, col C.int) string {
	ptr := C.sqlite3_column_text(stmt, col)
	return C.GoStringN((*C.char)(unsafe.Pointer(ptr)), C.sqlite3_column_bytes(stmt, col))
}

func (j *sqliteJournal) latest() (journalHead, string, error) {
	return j.readHead(true)
}

func (j *sqliteJournal) readHead(checkSequence bool) (journalHead, string, error) {
	const tail = " FROM slab_journal WHERE session=?1 ORDER BY revision DESC LIMIT 1"
	sql := "SELECT revision,snapshot,sha256"
	if checkSequence {
		// Seek the two newest revisions. Recovery must not scan historical snapshots.
		sql += ",(SELECT revision FROM slab_journal WHERE session=?1 ORDER BY revision DESC LIMIT 1 OFFSET 1)"
	}
	stmt, err := j.prepare(sql + tail)
	if err != nil {
		return journalHead{}, "", err
	}
	defer C.sqlite3_finalize(stmt)
	session := C.CString(j.session)
	defer C.free(unsafe.Pointer(session))
	if C.bind_copy(stmt, 1, session) != C.SQLITE_OK {
		return journalHead{}, "", j.failure("bind session")
	}
	switch C.sqlite3_step(stmt) {
	case C.SQLITE_DONE:
		return journalHead{}, "", nil
	case C.SQLITE_ROW:
	default:
		return journalHead{}, "", j.failure("read journal")
	}
	if C.sqlite3_column_type(stmt, 0) != C.SQLITE_INTEGER || C.sqlite3_column_type(stmt, 1) != C.SQLITE_TEXT || C.sqlite3_column_type(stmt, 2) != C.SQLITE_TEXT {
		return journalHead{}, "", fmt.Errorf("%w: invalid row types", ErrStoreCorrupt)
	}
	rev := C.sqlite3_column_int64(stmt, 0)
	if rev < 1 || checkSequence && C.sqlite3_column_int64(stmt, 3) != rev-1 {
		return journalHead{}, "", fmt.Errorf("%w: invalid revision sequence", ErrStoreCorrupt)
	}
	data, sum := column(stmt, 1), column(stmt, 2)
	if digest(data) != sum {
		return journalHead{}, "", fmt.Errorf("%w: checksum mismatch at revision %d", ErrStoreCorrupt, int64(rev))
	}
	return journalHead{int64(rev), sum}, data, nil
}

func (j *sqliteJournal) append(previous journalHead, data, checksum string) (err error) {
	if err = j.exec("BEGIN IMMEDIATE"); err != nil {
		return err
	}
	defer func() {
		if err != nil && C.sqlite3_get_autocommit(j.db) == 0 {
			err = errors.Join(err, j.exec("ROLLBACK"))
		}
	}()
	current, _, err := j.readHead(false)
	if err != nil {
		return err
	}
	if err := previous.match(current); err != nil {
		return err
	}
	if err := j.insert(previous.revision+1, data, checksum); err != nil {
		return err
	}
	return j.exec("COMMIT")
}

func (j *sqliteJournal) insert(revision int64, data, checksum string) error {
	stmt, err := j.prepare("INSERT INTO slab_journal(session,revision,snapshot,sha256) VALUES(?4,?1,?2,?3)")
	if err != nil {
		return err
	}
	defer C.sqlite3_finalize(stmt)
	if C.sqlite3_bind_int64(stmt, 1, C.sqlite3_int64(revision)) != C.SQLITE_OK {
		return j.failure("bind revision")
	}
	for i, text := range []string{data, checksum, j.session} {
		value := C.CString(text)
		rc := C.bind_copy(stmt, C.int(i+2), value)
		C.free(unsafe.Pointer(value))
		if rc != C.SQLITE_OK {
			return j.failure("bind snapshot")
		}
	}
	if C.sqlite3_step(stmt) != C.SQLITE_DONE {
		return j.failure("append journal")
	}
	if C.sqlite3_changes(j.db) != 1 {
		return errors.New("ecs: journal insert did not append exactly one revision")
	}
	return nil
}

// Use a single, query-only connection. Some SQLite builds need write access
// to establish WAL sidecars, even to read a closed journal. Never create a
// database or checkpoint it on close. Don't probe a live database via an
// extra descriptor: closing it could release SQLite's advisory locks.
func studioRows(path, session string, visit func(int64, string) error) error {
	name := C.CString(path)
	defer C.free(unsafe.Pointer(name))
	j := &sqliteJournal{session: session}
	if C.sqlite3_open_v2(name, &j.db, C.SQLITE_OPEN_READWRITE|C.SQLITE_OPEN_FULLMUTEX, nil) != C.SQLITE_OK {
		return errors.Join(j.failure("open history"), j.close())
	}
	if C.no_checkpoint_on_close(j.db) != C.SQLITE_OK {
		return errors.Join(j.failure("disable checkpoint"), j.close())
	}
	if err := j.exec("PRAGMA query_only=ON"); err != nil {
		return errors.Join(err, j.close())
	}
	err := j.readHistory(visit)
	native := C.sqlite3_errcode(j.db) == C.SQLITE_NOTADB
	if closeErr := j.close(); closeErr != nil {
		return errors.Join(err, closeErr)
	}
	if native {
		return studioNative(path, session, visit)
	}
	return err
}

func (j *sqliteJournal) readHistory(visit func(int64, string) error) error {
	if C.sqlite3_busy_timeout(j.db, 5000) != C.SQLITE_OK {
		return j.failure("busy timeout")
	}
	stmt, err := j.prepare("SELECT revision,snapshot,sha256 FROM slab_journal WHERE session=?1 ORDER BY revision")
	if err != nil {
		return err
	}
	defer C.sqlite3_finalize(stmt)
	session := C.CString(j.session)
	defer C.free(unsafe.Pointer(session))
	if C.bind_copy(stmt, 1, session) != C.SQLITE_OK {
		return j.failure("bind session")
	}
	for {
		switch C.sqlite3_step(stmt) {
		case C.SQLITE_DONE:
			return nil
		case C.SQLITE_ROW:
			rev, data := int64(C.sqlite3_column_int64(stmt, 0)), column(stmt, 1)
			if C.sqlite3_column_type(stmt, 0) != C.SQLITE_INTEGER || C.sqlite3_column_type(stmt, 1) != C.SQLITE_TEXT ||
				C.sqlite3_column_type(stmt, 2) != C.SQLITE_TEXT || digest(data) != column(stmt, 2) {
				return fmt.Errorf("%w: invalid history at revision %d", ErrStoreCorrupt, rev)
			}
			if err := visit(rev, data); err != nil {
				return err
			}
		default:
			return j.failure("read history")
		}
	}
}
