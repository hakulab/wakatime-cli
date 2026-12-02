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
					wantRead bool
				}{
					{"historical", cutoff, cutoff.Add(-time.Hour), false, false},
					{"recent", cutoff, cutoff.Add(time.Hour), false, true},
					{"at cutoff", cutoff, cutoff, false, true},
					{"no cutoff", time.Time{}, cutoff.Add(-time.Hour), false, true},
					{"recent WAL", cutoff, cutoff.Add(-time.Hour), true, true},
				} {
					t.Run(tc.name, func(t *testing.T) {
						home := updateTestHome(t)
						path := filepath.Join(home, ".gemini", product.appDir, directory, "one.db")

						db := updateDB(t, path)
						if tc.wal {
							updateSQL(t, db, `PRAGMA journal_mode = WAL`)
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

						// Leave only 1 KiB to prove historical payloads never consume the shared budget.
						budget := &aiSQLiteBudget{bytes: aiSQLiteByteLimit - 1024}
						ctx := context.WithValue(t.Context(), aiSQLiteBudgetKey{}, budget)

						_, err := (Gemini{After: tc.after}).antigravitySQLite(ctx, home)
						if tc.wantRead {
							require.ErrorContains(t, err, "sqlite parsing exceeded byte budget")
						} else {
							require.NoError(t, err)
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

			got := (Gemini{}).antigravityTools(transcript, root, steps, event, map[string]bool{})
			require.Len(t, got, 2)
			assert.Equal(t, heartbeat.FileType, got[1].EntityType)
			assert.Equal(t, tc.wantEntity, got[1].Entity)
			assert.Equal(t, heartbeat.PointerTo(tc.wantIsWrite), got[1].IsWrite)
			assert.Equal(t, tc.wantLineChanges, got[1].AILineChanges)
		})
	}
}
