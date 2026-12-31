//go:build (!freebsd && !openbsd && !netbsd && !dragonfly) || (freebsd && (amd64 || arm64)) || (openbsd && (amd64 || arm64))

package ai

import (
	"context"
	"database/sql"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/wakatime/wakatime-cli/pkg/ini"
	"github.com/wakatime/wakatime-cli/pkg/log"
)

const (
	antigravitySQLiteCursorVersion = 1
	antigravitySQLiteBatchSize     = 32
	antigravityStepsChunkSize      = 500
)

type antigravitySQLiteCursor struct {
	Version     int       `json:"version"`
	Cutoff      time.Time `json:"cutoff"`
	LastIdx     *int64    `json:"last_idx,omitempty"`
	Fingerprint string    `json:"fingerprint,omitempty"`
	Pending     bool      `json:"pending,omitempty"`
	LastStamp   time.Time `json:"last_stamp,omitzero"`
	SeenIDs     []string  `json:"seen_ids,omitempty"`
	SeenSteps   []uint64  `json:"seen_steps,omitempty"`
}

func (c *antigravitySQLiteCursor) resetProgress() {
	c.LastIdx = nil
	c.LastStamp = time.Time{}
	c.SeenIDs = nil
	c.SeenSteps = nil
}

type antigravityDBCandidate struct {
	transcript antigravityTranscript
	modTime    time.Time
}

type antigravityGenRow struct {
	idx int64
	raw []byte
}

type antigravityDecodedRow struct {
	idx         int64
	chat        []antigravityProtoField
	usage       []antigravityProtoField
	rawID       string
	id          string
	stamp       time.Time
	hasUsage    bool
	qualifies   bool
	stepIndices []uint64
}

type antigravityProtoField struct {
	number uint64
	value  uint64
	bytes  []byte
}

// Decode just the protobuf wire format; unknown fields remain safely skippable.
func antigravityProto(data []byte) []antigravityProtoField {
	var fields []antigravityProtoField

	for len(data) > 0 {
		tag, n := binary.Uvarint(data)
		if n <= 0 || tag>>3 == 0 {
			return nil
		}

		data = data[n:]

		field := antigravityProtoField{number: tag >> 3}
		switch tag & 7 {
		case 0:
			v, n := binary.Uvarint(data)
			if n <= 0 {
				return nil
			}

			field.value = v
			data = data[n:]
		case 1:
			if len(data) < 8 {
				return nil
			}

			data = data[8:]
		case 2:
			length, n := binary.Uvarint(data)
			if n <= 0 {
				return nil
			}

			data = data[n:]
			if length > uint64(len(data)) {
				return nil
			}

			field.bytes = data[:length]
			data = data[length:]
		case 5:
			if len(data) < 4 {
				return nil
			}

			data = data[4:]
		default:
			return nil
		}

		fields = append(fields, field)
	}

	return fields
}

func antigravityField(fields []antigravityProtoField, number uint64) antigravityProtoField {
	for _, field := range fields {
		if field.number == number {
			return field
		}
	}

	return antigravityProtoField{}
}

func antigravityProtoTime(field antigravityProtoField) time.Time {
	if stamp := genericAITime(string(field.bytes)); !stamp.IsZero() {
		return stamp
	}

	if len(field.bytes) > 0 {
		nested := antigravityProto(field.bytes)

		seconds := antigravityField(nested, 1).value

		nanos := antigravityField(nested, 2).value
		if seconds > 0 && seconds < 1<<62 && nanos < 1e9 {
			return time.Unix(int64(seconds), int64(nanos)).UTC()
		}
	}

	if field.value > 0 && field.value < 1<<62 {
		return genericAITime(int64(field.value))
	}

	return time.Time{}
}

func (g Gemini) antigravitySQLite(ctx context.Context, home string) (Heartbeats, error) {
	parseCtx, cancel := aiSQLiteContext(ctx)
	defer cancel()

	candidates, err := g.antigravityCandidateDBs(ctx, home)
	if err != nil {
		return nil, err
	}

	logger := log.Extract(ctx)

	var result Heartbeats

	for _, candidate := range candidates {
		parsed, err := g.parseAntigravityDB(parseCtx, candidate.transcript)
		result = append(result, parsed...)

		if err != nil {
			if ctx.Err() != nil {
				return nil, ctx.Err()
			}

			logger.Warnf("failed parsing Antigravity sqlite transcript %q: %s", candidate.transcript.path, err)

			if isAISQLiteBudgetErr(parseCtx, err) {
				break
			}
		}
	}

	return result, nil
}

func (g Gemini) antigravityCandidateDBs(ctx context.Context, home string) ([]antigravityDBCandidate, error) {
	cursorFiles, err := antigravityCursorFiles(ctx)
	if err != nil {
		return nil, err
	}

	var candidates []antigravityDBCandidate

	for _, product := range antigravityProductDirs() {
		for _, directory := range []string{"conversations", "implicit"} {
			paths, err := filepath.Glob(filepath.Join(home, ".gemini", product.appDir, directory, "*.db"))
			if err != nil {
				return nil, err
			}

			for _, path := range paths {
				sessionID := strings.TrimSuffix(filepath.Base(path), ".db")
				after := ParserConfig(g).sessionAfter(sessionID)

				modTime, ok := aiSQLiteModTime(path)
				if !after.IsZero() && (!ok || !timestampAtOrAfterCutoff(modTime, after)) {
					if !g.antigravityHasPendingCursor(ctx, path, cursorFiles) {
						continue
					}
				}

				candidates = append(candidates, antigravityDBCandidate{
					transcript: antigravityTranscript{
						path:             path,
						sessionID:        sessionID,
						entityName:       product.entityName,
						userAgentProduct: product.userAgentProduct + "/unknown",
					},
					modTime: modTime,
				})
			}
		}
	}

	slices.SortFunc(candidates, func(a, b antigravityDBCandidate) int {
		if cmp := a.modTime.Compare(b.modTime); cmp != 0 {
			return cmp
		}

		return strings.Compare(a.transcript.path, b.transcript.path)
	})

	return candidates, nil
}

func antigravityCursorFiles(ctx context.Context) (map[string]struct{}, error) {
	dir, err := ini.WakaResourcesDir(ctx)
	if err != nil {
		return nil, err
	}

	cursorDir := filepath.Join(dir, "ai-sqlite")

	entries, err := os.ReadDir(cursorDir)
	if err != nil {
		// On Windows, ReadDir on a regular file returns ENOTDIR (ERROR_PATH_NOT_FOUND), which
		// satisfies os.IsNotExist, so stat the path to distinguish a missing directory.
		if _, statErr := os.Stat(cursorDir); os.IsNotExist(statErr) {
			return nil, nil
		}

		return nil, err
	}

	files := make(map[string]struct{}, len(entries))
	for _, entry := range entries {
		if !entry.IsDir() {
			files[entry.Name()] = struct{}{}
		}
	}

	return files, nil
}

func (g Gemini) antigravityHasPendingCursor(
	ctx context.Context,
	path string,
	cursorFiles map[string]struct{},
) bool {
	if len(cursorFiles) == 0 {
		return false
	}

	cursorPath, err := aiSQLiteCursorPath(ctx, g.Name(), path, "antigravity")
	if err != nil {
		return false
	}

	if _, exists := cursorFiles[filepath.Base(cursorPath)]; !exists {
		return false
	}

	cursor, err := readAntigravitySQLiteCursor(ctx, cursorPath)

	return err == nil && cursor.Version == antigravitySQLiteCursorVersion && cursor.Pending
}

func (g Gemini) parseAntigravityDB(ctx context.Context, transcript antigravityTranscript) (Heartbeats, error) {
	after := ParserConfig(g).sessionAfter(transcript.sessionID)

	cursorPath, err := aiSQLiteCursorPath(ctx, g.Name(), transcript.path, "antigravity")
	if err != nil {
		return nil, err
	}

	fingerprint, err := aiSQLiteFingerprint(transcript.path)
	if err != nil {
		return nil, err
	}

	cursor, err := readAntigravitySQLiteCursor(ctx, cursorPath)
	if err != nil {
		return nil, err
	}

	if cursor.Version != antigravitySQLiteCursorVersion || after.Before(cursor.Cutoff) {
		cursor = antigravitySQLiteCursor{
			Version: antigravitySQLiteCursorVersion,
			Cutoff:  after,
		}
	}

	if !cursor.Pending && cursor.Fingerprint == fingerprint {
		return nil, nil
	}

	if !cursor.Pending {
		cursor.Cutoff = after
		cursor.Pending = true
	}

	cursor.Fingerprint = fingerprint

	db, err := openAISQLiteDB(ctx, transcript.path)
	if err != nil {
		return nil, err
	}
	defer db.Close() // nolint:errcheck

	tables, err := genericAISQLiteTables(ctx, db)
	if err != nil {
		return nil, err
	}

	if !slices.Contains(tables, "gen_metadata") {
		cursor.Pending = false

		if err := writeAntigravitySQLiteCursor(cursorPath, cursor); err != nil {
			return nil, err
		}

		return nil, nil
	}

	hasSteps := slices.Contains(tables, "steps")

	done, err := prepareAntigravityCursor(ctx, db, cursorPath, &cursor)
	if err != nil || done {
		return nil, err
	}

	clock, err := newTranscriptClock(ctx, transcript.path)
	if err != nil {
		return nil, err
	}

	clock.previous = cursor.LastStamp

	return g.parseAntigravityBatches(ctx, db, transcript, cursorPath, hasSteps, clock, cursor)
}

func readAntigravitySQLiteCursor(ctx context.Context, path string) (antigravitySQLiteCursor, error) {
	contents, err := os.ReadFile(filepath.Clean(path))
	if os.IsNotExist(err) {
		return antigravitySQLiteCursor{}, nil
	}

	if err != nil {
		return antigravitySQLiteCursor{}, err
	}

	var cursor antigravitySQLiteCursor
	if err := json.Unmarshal(contents, &cursor); err != nil {
		log.Extract(ctx).Warnf("failed decoding Antigravity sqlite cursor %q, resetting: %s", path, err)
		return antigravitySQLiteCursor{}, nil
	}

	return cursor, nil
}

func writeAntigravitySQLiteCursor(path string, cursor antigravitySQLiteCursor) error {
	contents, err := json.Marshal(cursor)
	if err != nil {
		return err
	}

	return atomicWriteFile(filepath.Dir(path), ".cursor-*", path, contents)
}

func prepareAntigravityCursor(
	ctx context.Context,
	db *sql.DB,
	cursorPath string,
	cursor *antigravitySQLiteCursor,
) (bool, error) {
	var maxIdx sql.NullInt64
	if err := db.QueryRowContext(ctx, `SELECT MAX(idx) FROM gen_metadata`).Scan(&maxIdx); err != nil {
		return false, err
	}

	if !maxIdx.Valid {
		cursor.Pending = false
		cursor.resetProgress()

		return true, writeAntigravitySQLiteCursor(cursorPath, *cursor)
	}

	if cursor.LastIdx != nil && maxIdx.Int64 < *cursor.LastIdx {
		cursor.resetProgress()

		return false, nil
	}

	if cursor.LastIdx != nil && maxIdx.Int64 == *cursor.LastIdx {
		cursor.Pending = false

		return true, writeAntigravitySQLiteCursor(cursorPath, *cursor)
	}

	return false, nil
}

func (g Gemini) parseAntigravityBatches(
	ctx context.Context,
	db *sql.DB,
	transcript antigravityTranscript,
	cursorPath string,
	hasSteps bool,
	clock *transcriptClock,
	cursor antigravitySQLiteCursor,
) (Heartbeats, error) {
	seenIDs := make(map[string]bool, len(cursor.SeenIDs))
	for _, id := range cursor.SeenIDs {
		seenIDs[id] = true
	}

	seenSteps := make(map[uint64]bool, len(cursor.SeenSteps))
	for _, step := range cursor.SeenSteps {
		seenSteps[step] = true
	}

	lastCompletedStamp := cursor.LastStamp

	var (
		result   Heartbeats
		parseErr error
	)

	for cursor.Pending {
		batch, hasMore, batchErr := antigravityGenBatch(ctx, db, cursor.LastIdx)
		decoded := antigravityPrepareBatch(batch, cursor.Cutoff, clock, seenIDs)

		for _, row := range decoded {
			var rowSteps map[uint64][]byte

			if row.hasUsage && row.qualifies && hasSteps && len(row.stepIndices) > 0 {
				unseenSteps := antigravityUnseenSteps(row.stepIndices, seenSteps)
				if len(unseenSteps) > 0 {
					var err error

					rowSteps, err = antigravityFetchSteps(ctx, db, unseenSteps)
					if err != nil {
						parseErr = err
						break
					}
				}
			}

			if row.hasUsage {
				seenIDs[row.id] = true
				if row.rawID != "" {
					cursor.SeenIDs = append(cursor.SeenIDs, row.rawID)
				}

				if !row.stamp.IsZero() {
					lastCompletedStamp = row.stamp
				}

				if row.qualifies {
					emitted, newSteps := g.antigravityRow(transcript, row, rowSteps, seenSteps)
					result = append(result, emitted...)
					cursor.SeenSteps = append(cursor.SeenSteps, newSteps...)
				}
			}

			idx := row.idx
			cursor.LastIdx = &idx
		}

		if parseErr != nil {
			break
		}

		if batchErr != nil {
			parseErr = batchErr
			break
		}

		if !hasMore {
			cursor.Pending = false
			break
		}
	}

	cursor.LastStamp = lastCompletedStamp

	if err := clock.save(); err != nil {
		if parseErr == nil {
			return result, err
		}

		log.Extract(ctx).Warnf("failed saving Antigravity transcript timestamps for %q: %s", transcript.path, err)
	}

	if err := writeAntigravitySQLiteCursor(cursorPath, cursor); err != nil {
		if parseErr == nil {
			return result, err
		}

		log.Extract(ctx).Warnf("failed saving Antigravity sqlite cursor %q: %s", cursorPath, err)
	}

	return result, parseErr
}

func antigravityGenBatch(ctx context.Context, db *sql.DB, lastIdx *int64) ([]antigravityGenRow, bool, error) {
	limit := antigravitySQLiteBatchSize + 1

	var (
		rows *sql.Rows
		err  error
	)

	if lastIdx == nil {
		rows, err = db.QueryContext(
			ctx,
			`SELECT idx, data FROM gen_metadata ORDER BY idx LIMIT ?`,
			limit,
		)
	} else {
		rows, err = db.QueryContext(
			ctx,
			`SELECT idx, data FROM gen_metadata WHERE idx > ? ORDER BY idx LIMIT ?`,
			*lastIdx,
			limit,
		)
	}

	if err != nil {
		return nil, true, err
	}

	budget, _ := ctx.Value(aiSQLiteBudgetKey{}).(*aiSQLiteBudget)

	var (
		batch      []antigravityGenRow
		batchBytes int64
		hasMore    bool
	)

	for rows.Next() {
		if len(batch) == antigravitySQLiteBatchSize {
			hasMore = true
			break
		}

		var (
			idx int64
			raw []byte
		)

		if err := rows.Scan(&idx, &raw); err != nil {
			_ = rows.Close()
			return batch, true, err
		}

		rowBytes := int64(len(raw))
		if len(batch) > 0 && (batchBytes+rowBytes > aiSQLiteByteLimit/4 ||
			(budget != nil && budget.bytes+rowBytes > aiSQLiteByteLimit)) {
			hasMore = true
			break
		}

		if err := aiSQLiteRead(ctx, string(raw)); err != nil {
			_ = rows.Close()
			return batch, true, err
		}

		batchBytes += rowBytes

		batch = append(batch, antigravityGenRow{idx: idx, raw: raw})
	}

	err = rows.Err()
	_ = rows.Close()

	return batch, hasMore, err
}

func antigravityPrepareBatch(
	batch []antigravityGenRow,
	cutoff time.Time,
	clock *transcriptClock,
	seenIDs map[string]bool,
) []antigravityDecodedRow {
	decoded := make([]antigravityDecodedRow, len(batch))
	batchSeenIDs := make(map[string]bool, len(batch))

	for i, row := range batch {
		entry := antigravityDecodedRow{idx: row.idx}
		root := antigravityProto(row.raw)
		chat := antigravityProto(antigravityField(root, 1).bytes)
		usage := antigravityProto(antigravityField(chat, 4).bytes)

		if len(usage) == 0 {
			decoded[i] = entry
			continue
		}

		rawID := string(antigravityField(usage, 11).bytes)
		id := rawID

		if id == "" {
			id = fmt.Sprint(row.idx)
		}

		if seenIDs[id] || batchSeenIDs[id] {
			decoded[i] = entry
			continue
		}

		batchSeenIDs[id] = true
		metadata := antigravityProto(antigravityField(chat, 9).bytes)
		stamp := clock.resolve(id, antigravityProtoTime(antigravityField(metadata, 4)))

		entry.chat = chat
		entry.usage = usage
		entry.rawID = rawID
		entry.id = id
		entry.stamp = stamp
		entry.hasUsage = true

		if timestampAtOrAfterCutoff(stamp, cutoff) {
			entry.qualifies = true
			entry.stepIndices = antigravityStepIndices(root)
		}

		decoded[i] = entry
	}

	return decoded
}

func antigravityUnseenSteps(stepIndices []uint64, seenSteps map[uint64]bool) []uint64 {
	var (
		unseen []uint64
		added  map[uint64]bool
	)

	for _, stepIdx := range stepIndices {
		if seenSteps[stepIdx] || added[stepIdx] {
			continue
		}

		if added == nil {
			added = make(map[uint64]bool, len(stepIndices))
		}

		added[stepIdx] = true
		unseen = append(unseen, stepIdx)
	}

	return unseen
}

func antigravityFetchSteps(ctx context.Context, db *sql.DB, indices []uint64) (map[uint64][]byte, error) {
	steps := make(map[uint64][]byte, len(indices))

	for chunk := range slices.Chunk(indices, antigravityStepsChunkSize) {
		args := make([]any, 0, len(chunk))

		for _, idx := range chunk {
			if idx <= math.MaxInt64 {
				args = append(args, int64(idx))
			}
		}

		if len(args) == 0 {
			continue
		}

		placeholders := strings.Repeat("?,", len(args)-1) + "?"
		// nolint:gosec // placeholders contains only generated "?" bind parameters.
		rows, err := db.QueryContext(ctx, "SELECT idx, metadata FROM steps WHERE idx IN ("+placeholders+")", args...)
		if err != nil {
			return nil, err
		}

		for rows.Next() {
			var (
				idx      uint64
				metadata []byte
			)

			if err := rows.Scan(&idx, &metadata); err != nil {
				_ = rows.Close()
				return nil, err
			}

			if err := aiSQLiteRead(ctx, string(metadata)); err != nil {
				_ = rows.Close()
				return nil, err
			}

			steps[idx] = metadata
		}

		err = rows.Err()
		_ = rows.Close()

		if err != nil {
			return nil, err
		}
	}

	return steps, nil
}

func antigravityStepIndices(root []antigravityProtoField) []uint64 {
	var indices []uint64

	for _, field := range root {
		if field.number != 2 {
			continue
		}

		if field.bytes == nil {
			indices = append(indices, field.value)
			continue
		}

		data := field.bytes
		for len(data) > 0 {
			index, n := binary.Uvarint(data)
			if n <= 0 {
				break
			}

			indices = append(indices, index)
			data = data[n:]
		}
	}

	return indices
}

func (g Gemini) antigravityRow(
	transcript antigravityTranscript,
	row antigravityDecodedRow,
	steps map[uint64][]byte,
	seenSteps map[uint64]bool,
) (Heartbeats, []uint64) {
	model := string(antigravityField(row.chat, 19).bytes)
	if model == "" {
		model = string(antigravityField(row.chat, 21).bytes)
	}

	if model == "" {
		for _, field := range row.chat {
			if field.number == 20 {
				pair := antigravityProto(field.bytes)
				if string(antigravityField(pair, 1).bytes) == "model_enum" {
					model = string(antigravityField(pair, 2).bytes)
				}
			}
		}
	}

	input := antigravityField(row.usage, 2).value
	if input == 0 {
		input = antigravityField(row.usage, 1).value
	}

	output := antigravityField(row.usage, 3).value
	if output == 0 {
		output = antigravityField(row.usage, 9).value + antigravityField(row.usage, 10).value
	}

	if input > 1<<62 || output > 1<<62 {
		return nil, nil
	}

	event := genericAIEvent{
		sessionID:   transcript.sessionID,
		model:       model,
		timestamp:   row.stamp,
		input:       int64(input),
		output:      int64(output),
		tokensFound: true,
	}

	emitted := genericAIEventHeartbeats(g, ParserConfig(g), event)
	for i := range emitted {
		emitted[i].Entity = transcript.entityName
		emitted[i].UserAgent = aiUserAgentWithModelAndEditor(
			emitted[i].Entity, g.UserAgents, g.FallbackUserAgent,
			model, "", transcript.userAgentProduct,
		)
	}

	tools, newSteps := g.antigravityTools(transcript, row.stepIndices, steps, event, seenSteps)

	return append(emitted, tools...), newSteps
}

func (g Gemini) antigravityTools(
	transcript antigravityTranscript,
	stepIndices []uint64,
	steps map[uint64][]byte,
	event genericAIEvent,
	seenSteps map[uint64]bool,
) (Heartbeats, []uint64) {
	var (
		result   Heartbeats
		newSteps []uint64
	)

	model, stamp := event.model, event.timestamp

	for _, index := range stepIndices {
		if seenSteps[index] {
			continue
		}

		seenSteps[index] = true
		newSteps = append(newSteps, index)

		for _, field := range antigravityProto(steps[index]) {
			if field.number != 4 {
				continue
			}

			tool := antigravityProto(field.bytes)
			name := string(antigravityField(tool, 2).bytes)

			var args map[string]any
			if json.Unmarshal(antigravityField(tool, 3).bytes, &args) != nil {
				continue
			}
			// A reference from committed generation metadata establishes completion.
			file := firstNonEmptyString(
				genericAIString(args["TargetFile"]),
				genericAIString(args["AbsolutePath"]),
				genericAIString(args["file_path"]),
				genericAIString(args["Path"]),
				genericAIString(args["path"]),
			)
			if file == "" {
				continue
			}

			write := name == "write_to_file" || name == "replace_file_content" || name == "multi_replace_file_content" ||
				name == "write_file" || name == "edit_file"

			activity := genericAIEvent{
				sessionID:   transcript.sessionID,
				model:       model,
				timestamp:   stamp,
				filePath:    file,
				toolName:    name,
				isWrite:     write,
				lineChanges: antigravityToolLineChanges(name, args),
			}

			emitted := genericAIEventHeartbeats(g, ParserConfig(g), activity)
			for i := range emitted {
				emitted[i].UserAgent = aiUserAgentWithModelAndEditor(
					emitted[i].Entity, g.UserAgents,
					g.FallbackUserAgent, model, "", transcript.userAgentProduct,
				)
			}

			result = append(result, emitted...)
		}
	}

	return result, newSteps
}

func antigravityToolLineChanges(name string, args map[string]any) *int {
	switch name {
	case "write_to_file":
		if content, ok := args["CodeContent"].(string); ok {
			count := countStringLines(content)
			return &count
		}
	case "write_file":
		if content, ok := args["Content"].(string); ok {
			count := countStringLines(content)
			return &count
		}
	case "edit_file":
		target, hasTarget := args["Target"].(string)
		replacement, hasReplacement := args["Replacement"].(string)

		if !hasTarget && !hasReplacement {
			return nil
		}

		count := countStringLines(replacement) - countStringLines(target)

		return &count
	}

	return nil
}
