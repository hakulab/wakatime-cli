//go:build (!freebsd && !openbsd && !netbsd && !dragonfly) || (freebsd && (amd64 || arm64)) || (openbsd && (amd64 || arm64))

package ai

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"

	"github.com/wakatime/wakatime-cli/pkg/heartbeat"

	"github.com/stretchr/testify/assert"
	"github.com/stretchr/testify/require"
)

func TestAntigravitySQLiteModifiedAfter(t *testing.T) {
	cutoff := time.Date(2026, 9, 20, 10, 0, 0, 0, time.UTC)

	for _, product := range antigravityProductDirs() {
		for _, directory := range []string{"conversations", "implicit"} {
			t.Run(product.appDir+"/"+directory, func(t *testing.T) {
				for _, tc := range []struct {
					name     string
					after    time.Time
					modified time.Time
					wal      bool
					emptyWAL bool
					wantRead bool
				}{
					{"historical", cutoff, cutoff.Add(-time.Hour), false, false, false},
					{"recent", cutoff, cutoff.Add(time.Hour), false, false, true},
					{"at cutoff", cutoff, cutoff, false, false, true},
					{"no cutoff", time.Time{}, cutoff.Add(-time.Hour), false, false, true},
					{"recent WAL", cutoff, cutoff.Add(-time.Hour), true, false, true},
					{"zero-byte recent WAL", cutoff, cutoff.Add(-time.Hour), false, true, false},
				} {
					t.Run(tc.name, func(t *testing.T) {
						home := updateTestHome(t)
						path := filepath.Join(home, ".gemini", product.appDir, directory, "one.db")

						db := updateDB(t, path)
						if tc.wal {
							updateSQL(t, db, `PRAGMA journal_mode = WAL; PRAGMA wal_autocheckpoint = 0`)
						}

						updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB)`)
						updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`, strings.Repeat("x", 2048))

						if !tc.wal {
							require.NoError(t, db.Close())
						}

						require.NoError(t, os.Chtimes(path, tc.modified, tc.modified))

						if tc.wal {
							recent := cutoff.Add(time.Hour)
							require.NoError(t, os.Chtimes(path+"-wal", recent, recent))
						}

						if tc.emptyWAL {
							recent := cutoff.Add(time.Hour)

							require.NoError(t, os.WriteFile(path+"-wal", nil, 0o600))
							require.NoError(t, os.Chtimes(path+"-wal", recent, recent))
						}

						// Leave only 1 KiB to prove historical payloads never consume the SQLite budget.
						budget := &aiSQLiteBudget{bytes: aiSQLiteByteLimit - 1024}
						ctx := context.WithValue(t.Context(), aiSQLiteBudgetKey{}, budget)

						_, err := (Gemini{After: tc.after}).antigravitySQLite(ctx, home)
						require.NoError(t, err)

						if tc.wantRead {
							assert.Greater(t, budget.bytes, int64(aiSQLiteByteLimit))
						} else {
							assert.EqualValues(t, aiSQLiteByteLimit-1024, budget.bytes)
						}
					})
				}
			})
		}
	}
}

func appendAntigravityProtoBytes(dst []byte, fieldNum uint64, data []byte) []byte {
	dst = binary.AppendUvarint(dst, (fieldNum<<3)|2)
	dst = binary.AppendUvarint(dst, uint64(len(data)))

	return append(dst, data...)
}

func encodeAntigravityToolStep(t *testing.T, name string, args map[string]any) []byte {
	t.Helper()

	rawArgs, err := json.Marshal(args)
	require.NoError(t, err)

	var tool []byte

	tool = appendAntigravityProtoBytes(tool, 2, []byte(name))
	tool = appendAntigravityProtoBytes(tool, 3, rawArgs)

	return appendAntigravityProtoBytes(nil, 4, tool)
}

func TestAntigravityTools(t *testing.T) {
	stamp := time.Date(2026, 12, 2, 11, 0, 0, 0, time.UTC)
	transcript := antigravityTranscript{
		sessionID:        "session-1",
		entityName:       "Antigravity CLI",
		userAgentProduct: "antigravity-cli",
	}
	event := genericAIEvent{
		sessionID: "session-1",
		model:     "gemini-2.5-pro",
		timestamp: stamp,
	}

	tests := []struct {
		name            string
		toolName        string
		args            map[string]any
		wantEntity      string
		wantIsWrite     bool
		wantLineChanges *int
	}{
		{
			name:        "cli read_file with Path",
			toolName:    "read_file",
			args:        map[string]any{"Path": "/workspace/src/main.rs", "StartLine": 1, "EndLine": 50},
			wantEntity:  "/workspace/src/main.rs",
			wantIsWrite: false,
		},
		{
			name:        "cli read_file with lowercase path",
			toolName:    "read_file",
			args:        map[string]any{"path": "/workspace/src/lib.rs"},
			wantEntity:  "/workspace/src/lib.rs",
			wantIsWrite: false,
		},
		{
			name:     "cli write_file with Path and Content",
			toolName: "write_file",
			args: map[string]any{
				"Path":      "/workspace/src/new.rs",
				"Content":   "fn main() {\n\tprintln!(\"hi\");\n}",
				"Overwrite": true,
			},
			wantEntity:      "/workspace/src/new.rs",
			wantIsWrite:     true,
			wantLineChanges: heartbeat.PointerTo(3),
		},
		{
			name:     "cli edit_file adding lines",
			toolName: "edit_file",
			args: map[string]any{
				"Path":        "/workspace/src/main.rs",
				"Target":      "let x = 1;",
				"Replacement": "let x = 1;\nlet y = 2;\nlet z = 3;",
			},
			wantEntity:      "/workspace/src/main.rs",
			wantIsWrite:     true,
			wantLineChanges: heartbeat.PointerTo(2),
		},
		{
			name:     "cli edit_file deleting lines",
			toolName: "edit_file",
			args: map[string]any{
				"Path":        "/workspace/src/main.rs",
				"Target":      "line1\nline2\nline3",
				"Replacement": "line1",
			},
			wantEntity:      "/workspace/src/main.rs",
			wantIsWrite:     true,
			wantLineChanges: heartbeat.PointerTo(-2),
		},
		{
			name:            "cli edit_file same line count",
			toolName:        "edit_file",
			args:            map[string]any{"Path": "/workspace/src/main.rs", "Target": "old", "Replacement": "new"},
			wantEntity:      "/workspace/src/main.rs",
			wantIsWrite:     true,
			wantLineChanges: heartbeat.PointerTo(0),
		},
		{
			name:     "ide write_to_file with TargetFile and CodeContent",
			toolName: "write_to_file",
			args: map[string]any{
				"TargetFile":  "/workspace/main.go",
				"CodeContent": "package main\n\nfunc main() {}",
			},
			wantEntity:      "/workspace/main.go",
			wantIsWrite:     true,
			wantLineChanges: heartbeat.PointerTo(3),
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			steps := map[uint64][]byte{
				1: encodeAntigravityToolStep(t, tc.toolName, tc.args),
			}

			got, _ := (Gemini{}).antigravityTools(transcript, []uint64{1}, steps, event, map[uint64]bool{})
			require.Len(t, got, 2)
			assert.Equal(t, heartbeat.FileType, got[1].EntityType)
			assert.Equal(t, tc.wantEntity, got[1].Entity)
			assert.Equal(t, heartbeat.PointerTo(tc.wantIsWrite), got[1].IsWrite)
			assert.Equal(t, tc.wantLineChanges, got[1].AILineChanges)
		})
	}
}

func encodeAntigravityGenRow(
	id, model, timestamp string,
	input, output uint64,
	stepIndices ...uint64,
) []byte {
	var usage []byte

	usage = append(usage, updateProtoInt(2, input)...)
	usage = append(usage, updateProtoInt(3, output)...)

	if id != "" {
		usage = append(usage, updateProtoBytes(11, []byte(id))...)
	}

	var chat []byte

	chat = append(chat, updateProtoBytes(4, usage)...)
	if model != "" {
		chat = append(chat, updateProtoBytes(19, []byte(model))...)
	}

	if timestamp != "" {
		chat = append(chat, updateProtoBytes(9, updateProtoBytes(4, []byte(timestamp)))...)
	}

	root := updateProtoBytes(1, chat)
	for _, idx := range stepIndices {
		root = append(root, updateProtoInt(2, idx)...)
	}

	return root
}

func antigravityBudgetCtx(t *testing.T, initialBytes int64) (context.Context, *aiSQLiteBudget) {
	t.Helper()

	budget := &aiSQLiteBudget{bytes: initialBytes}

	return context.WithValue(t.Context(), aiSQLiteBudgetKey{}, budget), budget
}

func TestAntigravitySQLiteUnchangedFastPath(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB); CREATE TABLE steps(idx INTEGER, metadata BLOB);`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 100, 20))
	require.NoError(t, db.Close())

	ctx, budget := antigravityBudgetCtx(t, 0)
	hh, err := (Gemini{}).antigravitySQLite(ctx, home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.Positive(t, budget.bytes)

	ctx2, budget2 := antigravityBudgetCtx(t, 0)
	hh, err = (Gemini{}).antigravitySQLite(ctx2, home)
	require.NoError(t, err)
	assert.Empty(t, hh)
	assert.Zero(t, budget2.bytes)
}

func TestAntigravitySQLiteIncrementalAppendAndTargetedSteps(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB); CREATE TABLE steps(idx INTEGER, metadata BLOB);`)

	row1 := encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 100, 20, 1)
	step1 := encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/one.go"})
	hugeUnreferencedStep := encodeAntigravityToolStep(t, "write_file", map[string]any{
		"Path":    "/workspace/unreferenced.go",
		"Content": strings.Repeat("x", 16384),
	})
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`, row1)
	updateSQL(t, db, `INSERT INTO steps VALUES(1, ?), (999, ?)`, step1, hugeUnreferencedStep)

	// Tight budget that fails if hugeUnreferencedStep (16 KiB) is ever read.
	ctx, budget := antigravityBudgetCtx(t, aiSQLiteByteLimit-4096)
	hh, err := (Gemini{}).antigravitySQLite(ctx, home)
	require.NoError(t, err)
	assert.LessOrEqual(t, budget.bytes, int64(aiSQLiteByteLimit))
	assert.EqualValues(t, 100, updateTotals(hh).input)

	row2 := encodeAntigravityGenRow("resp-2", "gemini-2.5-pro", "2026-09-20T10:01:00Z", 50, 10, 2)
	step2 := encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/two.go"})
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(2, ?)`, row2)
	updateSQL(t, db, `INSERT INTO steps VALUES(2, ?)`, step2)

	// Budget only fits row2 + step2, proving row1 and hugeUnreferencedStep are skipped.
	allowed := int64(len(row2) + len(step2))
	ctx2, budget2 := antigravityBudgetCtx(t, aiSQLiteByteLimit-allowed)
	hh, err = (Gemini{}).antigravitySQLite(ctx2, home)
	require.NoError(t, err)
	assert.EqualValues(t, aiSQLiteByteLimit, budget2.bytes)
	assert.EqualValues(t, 50, updateTotals(hh).input)

	var files []string

	for _, h := range hh {
		if h.EntityType == heartbeat.FileType {
			files = append(files, h.Entity)
		}
	}

	assert.Equal(t, []string{"/workspace/two.go"}, files)
}

func TestAntigravitySQLiteStepsUpdateOnlyHitsMaxIdxFastPath(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB); CREATE TABLE steps(idx INTEGER, metadata BLOB);`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 100, 20))

	hh, err := (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 1)

	// Updating steps changes the DB fingerprint while MAX(idx) stays unchanged.
	updateSQL(t, db, `INSERT INTO steps VALUES(5, ?)`,
		encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/pending.go"}))

	ctx, budget := antigravityBudgetCtx(t, 0)
	hh, err = (Gemini{}).antigravitySQLite(ctx, home)
	require.NoError(t, err)
	assert.Empty(t, hh)
	assert.Zero(t, budget.bytes)
}

func TestAntigravitySQLiteRewindResetsCursor(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?), (2, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 100, 20),
		encodeAntigravityGenRow("resp-2", "gemini-2.5-pro", "2026-09-20T11:00:00Z", 50, 10),
	)
	require.NoError(t, db.Close())

	t1 := time.Date(2026, 9, 20, 10, 0, 0, 0, time.UTC)
	t2 := time.Date(2026, 9, 20, 11, 0, 0, 0, time.UTC)

	hh, err := (Gemini{After: t2}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.EqualValues(t, 50, hh[0].AIInputTokens)

	hh, err = (Gemini{After: t1}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 2)
	assert.EqualValues(t, 150, updateTotals(hh).input)
}

func TestAntigravitySQLiteTruncationResetsCursor(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB); CREATE TABLE steps(idx INTEGER, metadata BLOB);`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?), (2, ?), (3, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 10, 1, 1),
		encodeAntigravityGenRow("resp-2", "gemini-2.5-pro", "2026-09-20T10:01:00Z", 20, 2),
		encodeAntigravityGenRow("resp-3", "gemini-2.5-pro", "2026-09-20T10:02:00Z", 30, 3),
	)
	updateSQL(t, db, `INSERT INTO steps VALUES(1, ?)`,
		encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/one.go"}))

	hh, err := (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	assert.EqualValues(t, 60, updateTotals(hh).input)

	// Syncing while gen_metadata is empty must clear seen IDs and steps.
	updateSQL(t, db, `DELETE FROM gen_metadata`)

	hh, err = (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	assert.Empty(t, hh)

	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?), (2, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:05:00Z", 77, 7, 1),
		encodeAntigravityGenRow("resp-2", "gemini-2.5-pro", "2026-09-20T10:06:00Z", 11, 1),
	)

	hh, err = (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	assert.EqualValues(t, 88, updateTotals(hh).input)

	var files []string

	for _, h := range hh {
		if h.EntityType == heartbeat.FileType {
			files = append(files, h.Entity)
		}
	}

	assert.Equal(t, []string{"/workspace/one.go"}, files)

	// Shrinking MAX(idx) directly without an empty sync must also reset progress.
	updateSQL(t, db, `DELETE FROM gen_metadata`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:07:00Z", 99, 9, 1))

	hh, err = (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	assert.EqualValues(t, 99, updateTotals(hh).input)
}

func TestAntigravitySQLiteWithoutGenMetadata(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE other(id INTEGER)`)
	require.NoError(t, db.Close())

	hh, err := (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	assert.Empty(t, hh)

	ctx, budget := antigravityBudgetCtx(t, 0)
	hh, err = (Gemini{}).antigravitySQLite(ctx, home)
	require.NoError(t, err)
	assert.Empty(t, hh)
	assert.Zero(t, budget.bytes)
}

func TestAntigravitySQLiteZeroIndexHandled(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(0, ?)`,
		encodeAntigravityGenRow("", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 42, 4))

	hh, err := (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.EqualValues(t, 42, hh[0].AIInputTokens)

	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?), (2, ?)`,
		encodeAntigravityGenRow("", "gemini-2.5-pro", "2026-09-20T10:01:00Z", 84, 8),
		[]byte("no-usage"),
	)

	hh, err = (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.EqualValues(t, 84, hh[0].AIInputTokens)
}

func TestAntigravitySQLiteClockPreviousContinuity(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)

	t1 := time.Date(2026, 9, 20, 10, 0, 0, 0, time.UTC)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", t1.Format(time.RFC3339), 10, 1))

	hh, err := (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 1)

	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(2, ?)`,
		encodeAntigravityGenRow("resp-2", "gemini-2.5-pro", "", 20, 2))

	future := t1.Add(24 * time.Hour)
	require.NoError(t, os.Chtimes(path, future, future))

	hh, err = (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.Equal(t, t1, heartbeatTime(hh[0].Time))
}

func TestAntigravitySQLiteDeduplicatesIDsAndStepsAcrossRuns(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB); CREATE TABLE steps(idx INTEGER, metadata BLOB);`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 100, 20, 1))
	updateSQL(t, db, `INSERT INTO steps VALUES(1, ?), (2, ?)`,
		encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/one.go"}),
		encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/two.go"}),
	)

	hh, err := (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	assert.EqualValues(t, 100, updateTotals(hh).input)

	// Row 2 duplicates resp-1 while row 3 has a new ID referencing already-seen step 1 and new step 2.
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(2, ?), (3, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:01:00Z", 999, 99, 2),
		encodeAntigravityGenRow("resp-2", "gemini-2.5-pro", "2026-09-20T10:02:00Z", 50, 10, 1, 2),
	)

	hh, err = (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	assert.EqualValues(t, 50, updateTotals(hh).input)

	var files []string

	for _, h := range hh {
		if h.EntityType == heartbeat.FileType {
			files = append(files, h.Entity)
		}
	}

	assert.Equal(t, []string{"/workspace/two.go"}, files)
}

func TestAntigravitySQLiteCorruptCursorSelfHeals(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 100, 20))
	require.NoError(t, db.Close())

	cursorPath, err := aiSQLiteCursorPath(t.Context(), (Gemini{}).Name(), path, "antigravity")
	require.NoError(t, err)
	require.NoError(t, os.MkdirAll(filepath.Dir(cursorPath), 0o700))
	require.NoError(t, os.WriteFile(cursorPath, []byte("{corrupt json"), 0o600))

	hh, err := (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.EqualValues(t, 100, hh[0].AIInputTokens)

	// Cursor was rewritten with valid JSON, so the next run hits the unchanged fast-path.
	hh, err = (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	assert.Empty(t, hh)
}

func TestAntigravitySQLiteOldestFirstAndPartialProgressOnBudget(t *testing.T) {
	home := updateTestHome(t)
	olderPath := filepath.Join(home, ".gemini", "antigravity", "conversations", "z-older.db")
	newerPath := filepath.Join(home, ".gemini", "antigravity", "conversations", "a-newer.db")
	newestPath := filepath.Join(home, ".gemini", "antigravity", "conversations", "b-newest.db")

	olderRow := encodeAntigravityGenRow("resp-old", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 11, 1)
	newerRow := encodeAntigravityGenRow("resp-new", "gemini-2.5-pro", "2026-09-20T11:00:00Z", 22, 2)
	newestRow := encodeAntigravityGenRow("resp-newest", "gemini-2.5-pro", "2026-09-20T12:00:00Z", 33, 3)

	olderDB := updateDB(t, olderPath)
	updateSQL(t, olderDB, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, olderDB, `INSERT INTO gen_metadata VALUES(1, ?)`, olderRow)
	require.NoError(t, olderDB.Close())

	newerDB := updateDB(t, newerPath)
	updateSQL(t, newerDB, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, newerDB, `INSERT INTO gen_metadata VALUES(1, ?)`, newerRow)
	require.NoError(t, newerDB.Close())

	newestDB := updateDB(t, newestPath)
	updateSQL(t, newestDB, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, newestDB, `INSERT INTO gen_metadata VALUES(1, ?)`, newestRow)
	require.NoError(t, newestDB.Close())

	t1 := time.Date(2026, 9, 20, 10, 0, 0, 0, time.UTC)
	t2 := time.Date(2026, 9, 20, 11, 0, 0, 0, time.UTC)
	t3 := time.Date(2026, 9, 20, 12, 0, 0, 0, time.UTC)

	require.NoError(t, os.Chtimes(olderPath, t1, t1))
	require.NoError(t, os.Chtimes(newerPath, t2, t2))
	require.NoError(t, os.Chtimes(newestPath, t3, t3))

	// Allow only enough bytes for olderRow so newerRow exhausts the budget before newestPath is opened.
	ctx, budget1 := antigravityBudgetCtx(t, aiSQLiteByteLimit-int64(len(olderRow)))
	hh, err := (Gemini{}).antigravitySQLite(ctx, home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.EqualValues(t, 11, hh[0].AIInputTokens)
	assert.EqualValues(t, aiSQLiteByteLimit+int64(len(newerRow)), budget1.bytes)

	newestCursorPath, err := aiSQLiteCursorPath(t.Context(), (Gemini{}).Name(), newestPath, "antigravity")
	require.NoError(t, err)

	_, statErr := os.Stat(newestCursorPath)
	assert.True(t, os.IsNotExist(statErr))

	// Next run skips z-older.db (unchanged fast-path) and parses a-newer.db and b-newest.db.
	ctx2, budget2 := antigravityBudgetCtx(t, 0)
	hh, err = (Gemini{}).antigravitySQLite(ctx2, home)
	require.NoError(t, err)
	require.Len(t, hh, 2)
	assert.EqualValues(t, 55, updateTotals(hh).input)
	assert.EqualValues(t, len(newerRow)+len(newestRow), budget2.bytes)
}

func TestAntigravitySQLiteMultiBatchPaginationAndResume(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)

	t1 := time.Date(2026, 9, 20, 10, 0, 0, 0, time.UTC)

	var first33Bytes int64

	for i := 1; i <= 35; i++ {
		row := encodeAntigravityGenRow(
			fmt.Sprintf("resp-%02d", i),
			"gemini-2.5-pro",
			t1.Format(time.RFC3339),
			10,
			1,
		)
		updateSQL(t, db, `INSERT INTO gen_metadata VALUES(?, ?)`, i, row)

		if i <= 33 {
			first33Bytes += int64(len(row))
		}
	}

	require.NoError(t, db.Close())
	require.NoError(t, os.Chtimes(path, t1, t1))

	// Finish batch 1 (32 rows) and one row of batch 2 before exhausting the byte budget.
	ctx1, _ := antigravityBudgetCtx(t, aiSQLiteByteLimit-first33Bytes)
	hh, err := (Gemini{After: t1}).antigravitySQLite(ctx1, home)
	require.NoError(t, err)
	require.Len(t, hh, 33)
	assert.EqualValues(t, 330, updateTotals(hh).input)

	// Advance After past the DB modTime and row timestamps while leaving the DB unchanged.
	// Also add an unseen historical DB to verify non-pending DBs are skipped when cursor files exist.
	unseenPath := filepath.Join(home, ".gemini", "antigravity", "conversations", "unseen.db")
	unseenDB := updateDB(t, unseenPath)
	updateSQL(t, unseenDB, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, unseenDB, `INSERT INTO gen_metadata VALUES(1, ?)`,
		encodeAntigravityGenRow("resp-unseen", "gemini-2.5-pro", t1.Format(time.RFC3339), 999, 99))
	require.NoError(t, unseenDB.Close())
	require.NoError(t, os.Chtimes(unseenPath, t1, t1))

	later := t1.Add(time.Hour)
	ctx2, _ := antigravityBudgetCtx(t, 0)
	hh, err = (Gemini{After: later}).antigravitySQLite(ctx2, home)
	require.NoError(t, err)
	require.Len(t, hh, 2)
	assert.EqualValues(t, 20, updateTotals(hh).input)

	ctx3, budget3 := antigravityBudgetCtx(t, 0)
	hh, err = (Gemini{After: later}).antigravitySQLite(ctx3, home)
	require.NoError(t, err)
	assert.Empty(t, hh)
	assert.Zero(t, budget3.bytes)
}

func TestAntigravitySQLiteStepsBudgetExhaustionRetriesBatch(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB); CREATE TABLE steps(idx INTEGER, metadata BLOB);`)

	row1 := encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 100, 20, 1)
	step1 := encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/one.go"})
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`, row1)
	updateSQL(t, db, `INSERT INTO steps VALUES(1, ?)`, step1)
	require.NoError(t, db.Close())

	// Fit row1 but exceed the byte budget while reading step1 in antigravityFetchSteps.
	ctx1, _ := antigravityBudgetCtx(t, aiSQLiteByteLimit-int64(len(row1)))
	hh, err := (Gemini{}).antigravitySQLite(ctx1, home)
	require.NoError(t, err)
	assert.Empty(t, hh)

	cursorPath, err := aiSQLiteCursorPath(t.Context(), (Gemini{}).Name(), path, "antigravity")
	require.NoError(t, err)

	cursor, err := readAntigravitySQLiteCursor(t.Context(), cursorPath)
	require.NoError(t, err)
	assert.True(t, cursor.Pending)
	assert.Nil(t, cursor.LastIdx)

	ctx2, _ := antigravityBudgetCtx(t, 0)
	hh, err = (Gemini{}).antigravitySQLite(ctx2, home)
	require.NoError(t, err)
	assert.EqualValues(t, 100, updateTotals(hh).input)

	var files []string

	for _, h := range hh {
		if h.EntityType == heartbeat.FileType {
			files = append(files, h.Entity)
		}
	}

	assert.Equal(t, []string{"/workspace/one.go"}, files)

	ctx3, budget3 := antigravityBudgetCtx(t, 0)
	hh, err = (Gemini{}).antigravitySQLite(ctx3, home)
	require.NoError(t, err)
	assert.Empty(t, hh)
	assert.Zero(t, budget3.bytes)
}

func TestAntigravitySQLiteMidBatchStepsBudgetProgress(t *testing.T) {
	fileEntities := func(hh Heartbeats) []string {
		var files []string

		for _, h := range hh {
			if h.EntityType == heartbeat.FileType {
				files = append(files, h.Entity)
			}
		}

		return files
	}

	t.Run("prefix progress on mid-batch step exhaustion", func(t *testing.T) {
		home := updateTestHome(t)
		path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
		db := updateDB(t, path)
		updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
		updateSQL(t, db, `CREATE TABLE steps(idx INTEGER, metadata BLOB);`)

		row1 := encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 10, 1, 1)
		row2 := encodeAntigravityGenRow("resp-2", "gemini-2.5-pro", "2026-09-20T10:01:00Z", 20, 2, 2)
		row3 := encodeAntigravityGenRow("resp-3", "gemini-2.5-pro", "2026-09-20T10:02:00Z", 30, 3, 3)

		step1 := encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/one.go"})
		step2 := encodeAntigravityToolStep(t, "write_file", map[string]any{
			"Path":    "/workspace/two.go",
			"Content": strings.Repeat("a", 512),
		})
		step3 := encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/three.go"})

		updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?), (2, ?), (3, ?)`, row1, row2, row3)
		updateSQL(t, db, `INSERT INTO steps VALUES(1, ?), (2, ?), (3, ?)`, step1, step2, step3)
		require.NoError(t, db.Close())

		// Fit all three gen_metadata rows plus step1 so step2 exhausts the budget mid-batch.
		allowed := int64(len(row1) + len(row2) + len(row3) + len(step1))
		ctx1, _ := antigravityBudgetCtx(t, aiSQLiteByteLimit-allowed)

		hh, err := (Gemini{}).antigravitySQLite(ctx1, home)
		require.NoError(t, err)
		assert.EqualValues(t, 10, updateTotals(hh).input)
		assert.Equal(t, []string{"/workspace/one.go"}, fileEntities(hh))

		cursorPath, err := aiSQLiteCursorPath(t.Context(), (Gemini{}).Name(), path, "antigravity")
		require.NoError(t, err)

		cursor, err := readAntigravitySQLiteCursor(t.Context(), cursorPath)
		require.NoError(t, err)
		assert.True(t, cursor.Pending)
		require.NotNil(t, cursor.LastIdx)
		assert.EqualValues(t, 1, *cursor.LastIdx)

		ctx2, budget2 := antigravityBudgetCtx(t, 0)
		hh, err = (Gemini{}).antigravitySQLite(ctx2, home)
		require.NoError(t, err)
		assert.EqualValues(t, 50, updateTotals(hh).input)
		assert.Equal(t, []string{"/workspace/two.go", "/workspace/three.go"}, fileEntities(hh))
		assert.EqualValues(t, len(row2)+len(row3)+len(step2)+len(step3), budget2.bytes)

		ctx3, budget3 := antigravityBudgetCtx(t, 0)
		hh, err = (Gemini{}).antigravitySQLite(ctx3, home)
		require.NoError(t, err)
		assert.Empty(t, hh)
		assert.Zero(t, budget3.bytes)
	})

	t.Run("gen_metadata budget cap leaves headroom for steps", func(t *testing.T) {
		home := updateTestHome(t)
		path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
		db := updateDB(t, path)
		updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
		updateSQL(t, db, `CREATE TABLE steps(idx INTEGER, metadata BLOB);`)

		row1 := encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 10, 1, 1)
		row2 := encodeAntigravityGenRow(
			"resp-2", "gemini-2.5-pro-"+strings.Repeat("x", 256), "2026-09-20T10:01:00Z", 20, 2, 2,
		)
		row3 := encodeAntigravityGenRow("resp-3", "gemini-2.5-pro", "2026-09-20T10:02:00Z", 30, 3, 3)

		step1 := encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/one.go"})
		step2 := encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/two.go"})
		step3 := encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/three.go"})

		require.Greater(t, len(row2), len(step1))

		updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?), (2, ?), (3, ?)`, row1, row2, row3)
		updateSQL(t, db, `INSERT INTO steps VALUES(1, ?), (2, ?), (3, ?)`, step1, step2, step3)
		require.NoError(t, db.Close())

		// Allow only row1 + step1 so scanning row2 stops early and leaves headroom for step1.
		allowed := int64(len(row1) + len(step1))
		ctx1, _ := antigravityBudgetCtx(t, aiSQLiteByteLimit-allowed)

		hh, err := (Gemini{}).antigravitySQLite(ctx1, home)
		require.NoError(t, err)
		assert.EqualValues(t, 10, updateTotals(hh).input)
		assert.Equal(t, []string{"/workspace/one.go"}, fileEntities(hh))

		cursorPath, err := aiSQLiteCursorPath(t.Context(), (Gemini{}).Name(), path, "antigravity")
		require.NoError(t, err)

		cursor, err := readAntigravitySQLiteCursor(t.Context(), cursorPath)
		require.NoError(t, err)
		assert.True(t, cursor.Pending)
		require.NotNil(t, cursor.LastIdx)
		assert.EqualValues(t, 1, *cursor.LastIdx)

		ctx2, budget2 := antigravityBudgetCtx(t, 0)
		hh, err = (Gemini{}).antigravitySQLite(ctx2, home)
		require.NoError(t, err)
		assert.EqualValues(t, 50, updateTotals(hh).input)
		assert.Equal(t, []string{"/workspace/two.go", "/workspace/three.go"}, fileEntities(hh))
		assert.EqualValues(t, len(row2)+len(row3)+len(step2)+len(step3), budget2.bytes)

		ctx3, budget3 := antigravityBudgetCtx(t, 0)
		hh, err = (Gemini{}).antigravitySQLite(ctx3, home)
		require.NoError(t, err)
		assert.Empty(t, hh)
		assert.Zero(t, budget3.bytes)
	})
}

func TestAntigravitySQLiteSkipsCorruptDB(t *testing.T) {
	home := updateTestHome(t)
	corruptPath := filepath.Join(home, ".gemini", "antigravity", "conversations", "a-corrupt.db")
	validPath := filepath.Join(home, ".gemini", "antigravity", "conversations", "b-valid.db")

	require.NoError(t, os.MkdirAll(filepath.Dir(corruptPath), 0o700))
	require.NoError(t, os.WriteFile(corruptPath, []byte("not a sqlite db"), 0o600))

	db := updateDB(t, validPath)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 33, 3))
	require.NoError(t, db.Close())

	hh, err := (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.EqualValues(t, 33, hh[0].AIInputTokens)
}

func TestAntigravitySQLitePropagatesCancellation(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 10, 1))
	require.NoError(t, db.Close())

	ctx, cancel := context.WithCancel(t.Context())
	cancel()

	hh, err := (Gemini{}).antigravitySQLite(ctx, home)
	require.ErrorIs(t, err, context.Canceled)
	assert.Nil(t, hh)
}

func TestAntigravityRowModelAndTokenFallbacks(t *testing.T) {
	stamp := time.Date(2026, 9, 20, 10, 0, 0, 0, time.UTC)
	transcript := antigravityTranscript{
		sessionID:        "session-1",
		entityName:       "Antigravity",
		userAgentProduct: "antigravity/unknown",
	}

	modelEnumPair := append(
		updateProtoBytes(1, []byte("model_enum")),
		updateProtoBytes(2, []byte("gemini-2.5-flash"))...,
	)
	otherPair := append(
		updateProtoBytes(1, []byte("other_key")),
		updateProtoBytes(2, []byte("ignored-value"))...,
	)

	tests := []struct {
		name          string
		chat          []byte
		usage         []byte
		wantLen       int
		wantUserAgent string
		wantInput     int64
		wantOutput    int64
	}{
		{
			name:          "model from chat field 21 and token fallbacks",
			chat:          updateProtoBytes(21, []byte("gemini-2.5-pro")),
			usage:         append(updateProtoInt(1, 40), append(updateProtoInt(9, 12), updateProtoInt(10, 8)...)...),
			wantLen:       1,
			wantUserAgent: "gemini/2.5-pro antigravity/unknown",
			wantInput:     40,
			wantOutput:    20,
		},
		{
			name: "model from chat field 20 model_enum pair",
			chat: append(
				updateProtoBytes(20, otherPair),
				updateProtoBytes(20, modelEnumPair)...,
			),
			usage:         append(updateProtoInt(2, 15), updateProtoInt(3, 5)...),
			wantLen:       1,
			wantUserAgent: "gemini/2.5-flash antigravity/unknown",
			wantInput:     15,
			wantOutput:    5,
		},
		{
			name:    "token overflow returns no heartbeats",
			chat:    updateProtoBytes(19, []byte("gemini-2.5-pro")),
			usage:   append(updateProtoInt(2, (1<<62)+1), updateProtoInt(3, 5)...),
			wantLen: 0,
		},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			row := antigravityDecodedRow{
				idx:       1,
				chat:      antigravityProto(tc.chat),
				usage:     antigravityProto(tc.usage),
				stamp:     stamp,
				hasUsage:  true,
				qualifies: true,
			}

			got, newSteps := (Gemini{}).antigravityRow(transcript, row, nil, map[uint64]bool{})
			assert.Empty(t, newSteps)
			require.Len(t, got, tc.wantLen)

			if tc.wantLen == 0 {
				return
			}

			assert.Equal(t, tc.wantUserAgent, got[0].UserAgent)
			assert.Equal(t, tc.wantInput, got[0].AIInputTokens)
			assert.Equal(t, tc.wantOutput, got[0].AIOutputTokens)
		})
	}
}

func TestAntigravityFetchStepsSkipsOverflowIndices(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE steps(idx INTEGER, metadata BLOB);`)

	step1 := encodeAntigravityToolStep(t, "read_file", map[string]any{"Path": "/workspace/one.go"})
	updateSQL(t, db, `INSERT INTO steps VALUES(1, ?)`, step1)
	updateSQL(t, db, `INSERT INTO steps VALUES(?, ?)`, int64(math.MinInt64), []byte("sentinel"))

	got, err := antigravityFetchSteps(t.Context(), db, []uint64{math.MaxInt64 + 1})
	require.NoError(t, err)
	assert.Empty(t, got)

	got, err = antigravityFetchSteps(t.Context(), db, []uint64{math.MaxInt64 + 1, 1})
	require.NoError(t, err)
	assert.Equal(t, map[uint64][]byte{1: step1}, got)
}

func TestAntigravitySQLiteTieBreaksEqualModTimeByPath(t *testing.T) {
	home := updateTestHome(t)
	firstPath := filepath.Join(home, ".gemini", "antigravity", "conversations", "a-first.db")
	secondPath := filepath.Join(home, ".gemini", "antigravity", "conversations", "z-second.db")

	firstRow := encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 11, 1)
	secondRow := encodeAntigravityGenRow("resp-2", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 22, 2)

	db1 := updateDB(t, firstPath)
	updateSQL(t, db1, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, db1, `INSERT INTO gen_metadata VALUES(1, ?)`, firstRow)
	require.NoError(t, db1.Close())

	db2 := updateDB(t, secondPath)
	updateSQL(t, db2, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, db2, `INSERT INTO gen_metadata VALUES(1, ?)`, secondRow)
	require.NoError(t, db2.Close())

	sameTime := time.Date(2026, 9, 20, 10, 0, 0, 0, time.UTC)
	require.NoError(t, os.Chtimes(firstPath, sameTime, sameTime))
	require.NoError(t, os.Chtimes(secondPath, sameTime, sameTime))

	ctx, _ := antigravityBudgetCtx(t, aiSQLiteByteLimit-int64(len(firstRow)))

	hh, err := (Gemini{}).antigravitySQLite(ctx, home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.EqualValues(t, 11, hh[0].AIInputTokens)
}

func TestAntigravitySQLiteErrorPaths(t *testing.T) {
	t.Run("cursor directory is a regular file", func(t *testing.T) {
		home := updateTestHome(t)
		cursorDir := filepath.Join(os.Getenv("WAKATIME_HOME"), "ai-sqlite")
		require.NoError(t, os.WriteFile(cursorDir, []byte("not a dir"), 0o600))

		hh, err := (Gemini{}).antigravitySQLite(t.Context(), home)
		require.Error(t, err)
		assert.Nil(t, hh)
	})

	t.Run("missing database file", func(t *testing.T) {
		home := updateTestHome(t)
		transcript := antigravityTranscript{
			path:             filepath.Join(home, ".gemini", "antigravity", "conversations", "missing.db"),
			sessionID:        "missing",
			entityName:       "Antigravity",
			userAgentProduct: "antigravity/unknown",
		}

		hh, err := (Gemini{}).parseAntigravityDB(t.Context(), transcript)
		require.Error(t, err)
		assert.Nil(t, hh)
	})

	t.Run("cursor path is a directory", func(t *testing.T) {
		home := updateTestHome(t)
		path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
		db := updateDB(t, path)
		updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
		require.NoError(t, db.Close())

		cursorPath, err := aiSQLiteCursorPath(t.Context(), (Gemini{}).Name(), path, "antigravity")
		require.NoError(t, err)
		require.NoError(t, os.MkdirAll(cursorPath, 0o700))

		transcript := antigravityTranscript{
			path:             path,
			sessionID:        "session",
			entityName:       "Antigravity",
			userAgentProduct: "antigravity/unknown",
		}

		hh, err := (Gemini{}).parseAntigravityDB(t.Context(), transcript)
		require.Error(t, err)
		assert.Nil(t, hh)
	})

	t.Run("malformed gen_metadata schema", func(t *testing.T) {
		cases := []struct {
			name string
			sql  string
		}{
			{
				name: "missing idx column",
				sql:  `CREATE TABLE gen_metadata(other INTEGER);`,
			},
			{
				name: "missing data column",
				sql:  `CREATE TABLE gen_metadata(idx INTEGER); INSERT INTO gen_metadata VALUES(1);`,
			},
			{
				name: "null idx value",
				sql: `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);
					INSERT INTO gen_metadata VALUES(NULL, X'01'), (1, X'01');`,
			},
		}

		for _, tc := range cases {
			t.Run(tc.name, func(t *testing.T) {
				home := updateTestHome(t)
				path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
				db := updateDB(t, path)
				updateSQL(t, db, tc.sql)
				require.NoError(t, db.Close())

				transcript := antigravityTranscript{
					path:             path,
					sessionID:        "session",
					entityName:       "Antigravity",
					userAgentProduct: "antigravity/unknown",
				}

				hh, err := (Gemini{}).parseAntigravityDB(t.Context(), transcript)
				require.Error(t, err)
				assert.Empty(t, hh)
			})
		}
	})

	t.Run("cursor save error returns error or preserves parse error", func(t *testing.T) {
		home := updateTestHome(t)
		path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
		db := updateDB(t, path)
		updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)

		row := encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 10, 1)
		updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`, row)

		blocker := filepath.Join(t.TempDir(), "blocker")
		require.NoError(t, os.WriteFile(blocker, []byte("file"), 0o600))

		badCursorPath := filepath.Join(blocker, "cursor.json")
		clock, err := newTranscriptClock(t.Context(), path)
		require.NoError(t, err)

		transcript := antigravityTranscript{
			path:             path,
			sessionID:        "session",
			entityName:       "Antigravity",
			userAgentProduct: "antigravity/unknown",
		}
		cursor := antigravitySQLiteCursor{
			Version: antigravitySQLiteCursorVersion,
			Pending: true,
		}

		hh, err := (Gemini{}).parseAntigravityBatches(t.Context(), db, transcript, badCursorPath, false, clock, cursor)
		require.Error(t, err)
		require.Len(t, hh, 1)

		budgetCtx, _ := antigravityBudgetCtx(t, aiSQLiteByteLimit)

		hh, err = (Gemini{}).parseAntigravityBatches(budgetCtx, db, transcript, badCursorPath, false, clock, cursor)
		require.ErrorIs(t, err, errAISQLiteByteBudget)
		assert.Empty(t, hh)
	})
}
