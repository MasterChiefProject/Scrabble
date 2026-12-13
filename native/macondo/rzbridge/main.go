// rzbridge: line protocol for RackZero. Each input line is a CGP position (the
// player to move first; the opponent rack may be empty). Output: one line
//   PLACE row col dir WORD blanks   (dir 0 across, 1 down; WORD includes played-through
//                                    letters; blanks = comma list of word indices or -)
//   EXCH LETTERS   |   PASS   |   ERROR msg
// Flags: -bot simming|hasty|nosim-eg  -threads N
package main

import (
	"bufio"
	"context"
	"flag"
	"fmt"
	"os"
	"strings"

	"github.com/rs/zerolog"

	"github.com/domino14/macondo/ai/bot"
	"github.com/domino14/macondo/cgp"
	"github.com/domino14/macondo/config"
	"github.com/domino14/macondo/game"
	pb "github.com/domino14/macondo/gen/api/proto/macondo"
	"github.com/domino14/macondo/move"
)

func main() {
	botName := flag.String("bot", "simming", "simming | infer | hasty")
	threads := flag.Int("threads", 1, "sim / endgame / pre-endgame threads")
	ttFraction := flag.Float64("ttfraction", 0.005, "endgame/pre-endgame transposition table, fraction of RAM (Macondo default 0.25)")
	flag.Parse()
	endgameTT = *ttFraction
	zerolog.SetGlobalLevel(zerolog.ErrorLevel)
	cfg := config.DefaultConfig()
	codes := map[string]pb.BotRequest_BotCode{
		"simming": pb.BotRequest_SIMMING_BOT, "infer": pb.BotRequest_SIMMING_INFER_BOT,
		"hasty": pb.BotRequest_HASTY_BOT}
	code, ok := codes[*botName]
	if !ok {
		fmt.Fprintln(os.Stderr, "unknown bot", *botName)
		os.Exit(2)
	}
	in := bufio.NewScanner(os.Stdin)
	in.Buffer(make([]byte, 1<<20), 1<<20)
	out := bufio.NewWriter(os.Stdout)
	for in.Scan() {
		line := strings.TrimSpace(in.Text())
		if line == "" {
			continue
		}
		fmt.Fprintln(out, answer(cfg, line, code, *threads))
		out.Flush()
	}
}

var endgameTT float64

func answer(cfg *config.Config, line string, code pb.BotRequest_BotCode, threads int) string {
	parsed, err := cgp.ParseCGP(cfg, line)
	if err != nil {
		return "ERROR " + err.Error()
	}
	g := parsed.Game
	g.RecalculateBoard()
	conf := &bot.BotConfig{Config: *cfg, SimThreads: threads, EndgameThreads: threads,
		PreendgameThreads: threads, EndgameTTableFraction: endgameTT}
	p, err := bot.NewBotTurnPlayerFromGame(g, conf, code)
	if err != nil {
		return "ERROR " + err.Error()
	}
	m, err := p.BestPlay(context.Background())
	if err != nil {
		return "ERROR " + err.Error()
	}
	return describe(g, m)
}

func describe(g *game.Game, m *move.Move) string {
	switch m.Action() {
	case move.MoveTypePass:
		return "PASS"
	case move.MoveTypeExchange:
		return "EXCH " + m.TilesStringExchange()
	case move.MoveTypePlay:
	default:
		return "PASS"
	}
	row, col, vertical := m.CoordsAndVertical()
	dr, dc, dir := 0, 1, 0
	if vertical {
		dr, dc, dir = 1, 0, 1
	}
	var word strings.Builder
	blanks := []string{}
	for i, t := range m.Tiles() {
		r, c := row+i*dr, col+i*dc
		ml := t
		if t == 0 { // played through
			ml = g.Board().GetLetter(r, c)
		} else if t.IsBlanked() {
			blanks = append(blanks, fmt.Sprint(i))
		}
		word.WriteByte(byte('A' + int(ml.Unblank()) - 1))
	}
	b := "-"
	if len(blanks) > 0 {
		b = strings.Join(blanks, ",")
	}
	return fmt.Sprintf("PLACE %d %d %d %s %s %d", row, col, dir, word.String(), b, m.Score())
}
