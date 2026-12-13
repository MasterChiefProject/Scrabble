# Macondo as an evaluation opponent

Macondo (github.com/domino14/macondo, GPL-3) is the open-source engine behind
Woogles' BestBot. `evaluate.py --opponents macondo` plays its static bot (score +
leave values); `--opponents macondo-sim` plays its simming bot (Monte Carlo sim,
exact endgame and 1-in-bag pre-endgame solvers). Bridge: `python/rackzero/macondo.py`.

Setup (no root needed; about 2 GB):

    mkdir -p ~/engines && cd ~/engines
    curl -sSL https://go.dev/dl/go1.26.1.linux-amd64.tar.gz | tar xz
    git clone --depth 1 https://github.com/domino14/macondo.git
    mkdir -p macondo/cmd/rzbridge && cp ~/RackZero/native/macondo/rzbridge/main.go macondo/cmd/rzbridge/
    cd macondo && PATH=~/engines/go/bin:$PATH GOPATH=~/engines/gopath GOCACHE=~/engines/gocache \
        go build -o bin/rzbridge ./cmd/rzbridge
    mkdir -p ~/engines/mdata/lexica/gaddag ~/engines/mdata/strategy
    cp -r data/strategy/default ~/engines/mdata/strategy/ && cp -r data/letterdistributions ~/engines/mdata/
    # Woogles does not publish WOW24; build its KWG from our word list (verified round trip):
    python ~/RackZero/scripts/kwg_build.py ~/RackZero/WOW24v3.zip ~/engines/mdata/lexica/gaddag/NWLWOW24.kwg
    # Leave values: NWL23's (WOW24 is NWL-based; no WOW24 leaves are published).
    curl -sS -o ~/engines/mdata/lexica/gaddag/NWLWOW24.klv2 https://woogles.io/wasm/2026/NWL23.klv2

The lexicon is named NWLWOW24 because Macondo infers the alphabet (and default
strategy files) from the lexicon name's prefix.
