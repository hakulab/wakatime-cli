//go:build (!freebsd && !openbsd && !netbsd && !dragonfly) || (freebsd && (amd64 || arm64)) || (openbsd && (amd64 || arm64))

package ai

import (
	"context"
	"encoding/binary"
	"encoding/json"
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

						// Leave only 1 KiB to prove historical payloads never consume the shared budget.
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
			root := []antigravityProtoField{{number: 2, value: 1}}
			steps := map[uint64][]byte{
				1: encodeAntigravityToolStep(t, tc.toolName, tc.args),
			}

			got, _ := (Gemini{}).antigravityTools(transcript, root, steps, event, map[uint64]bool{})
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

	// Rewinding After before cursor.Cutoff resets the cursor and re-emits older rows.
	hh, err = (Gemini{After: t1}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 2)
	assert.EqualValues(t, 150, updateTotals(hh).input)
}

func TestAntigravitySQLiteTruncationResetsCursor(t *testing.T) {
	home := updateTestHome(t)
	path := filepath.Join(home, ".gemini", "antigravity", "conversations", "session.db")
	db := updateDB(t, path)
	updateSQL(t, db, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?), (2, ?), (3, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 10, 1),
		encodeAntigravityGenRow("resp-2", "gemini-2.5-pro", "2026-09-20T10:01:00Z", 20, 2),
		encodeAntigravityGenRow("resp-3", "gemini-2.5-pro", "2026-09-20T10:02:00Z", 30, 3),
	)

	hh, err := (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 3)

	// Truncate and recreate with a smaller MAX(idx) and reused response ID.
	updateSQL(t, db, `DELETE FROM gen_metadata`)
	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`,
		encodeAntigravityGenRow("resp-1", "gemini-2.5-pro", "2026-09-20T10:05:00Z", 77, 7))

	hh, err = (Gemini{}).antigravitySQLite(t.Context(), home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.EqualValues(t, 77, hh[0].AIInputTokens)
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

	updateSQL(t, db, `INSERT INTO gen_metadata VALUES(1, ?)`,
		encodeAntigravityGenRow("", "gemini-2.5-pro", "2026-09-20T10:01:00Z", 84, 8))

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

	// Append an unstamped row and bump mtime far into the future.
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

	// Row 2 duplicates resp-1; row 3 has a new ID but references already-seen step 1 and new step 2.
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

	olderRow := encodeAntigravityGenRow("resp-old", "gemini-2.5-pro", "2026-09-20T10:00:00Z", 11, 1)
	newerRow := encodeAntigravityGenRow("resp-new", "gemini-2.5-pro", "2026-09-20T11:00:00Z", 22, 2)

	olderDB := updateDB(t, olderPath)
	updateSQL(t, olderDB, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, olderDB, `INSERT INTO gen_metadata VALUES(1, ?)`, olderRow)
	require.NoError(t, olderDB.Close())

	newerDB := updateDB(t, newerPath)
	updateSQL(t, newerDB, `CREATE TABLE gen_metadata(idx INTEGER, data BLOB);`)
	updateSQL(t, newerDB, `INSERT INTO gen_metadata VALUES(1, ?)`, newerRow)
	require.NoError(t, newerDB.Close())

	t1 := time.Date(2026, 9, 20, 10, 0, 0, 0, time.UTC)
	t2 := time.Date(2026, 9, 20, 11, 0, 0, 0, time.UTC)

	require.NoError(t, os.Chtimes(olderPath, t1, t1))
	require.NoError(t, os.Chtimes(newerPath, t2, t2))

	// Allow only enough bytes for olderRow so newerRow exhausts the budget.
	ctx, _ := antigravityBudgetCtx(t, aiSQLiteByteLimit-int64(len(olderRow)))
	hh, err := (Gemini{}).antigravitySQLite(ctx, home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.EqualValues(t, 11, hh[0].AIInputTokens)

	// Next run skips z-older.db (unchanged fast-path) and parses a-newer.db.
	ctx2, budget2 := antigravityBudgetCtx(t, 0)
	hh, err = (Gemini{}).antigravitySQLite(ctx2, home)
	require.NoError(t, err)
	require.Len(t, hh, 1)
	assert.EqualValues(t, 22, hh[0].AIInputTokens)
	assert.EqualValues(t, len(newerRow), budget2.bytes)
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
