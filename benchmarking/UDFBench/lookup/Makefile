# Every measurement runs a UDF inside DuckDB: the two workloads against the
# existing database, the sweep against synthetic in-memory ones.
CXX ?= clang++
CXXFLAGS ?= -O3 -std=c++17 -march=native -Wall
DB ?= ../../../large.db
ARGS ?=
BIN = bin

# Prefer the native Homebrew installation on Apple Silicon.
BREW ?= $(shell if test -x /opt/homebrew/bin/brew; then echo /opt/homebrew/bin/brew; else command -v brew; fi)
DUCKDB_PREFIX ?= $(shell $(BREW) --prefix duckdb 2>/dev/null)
# vendor/frozen is upstream https://github.com/serge-sans-paille/frozen at
# b07a5c8187bc3e6f1461efab89fe07f467e300db (2026-04-20), Apache 2.0, headers
# only -- checked in so a fresh clone builds with no network and no setup.
FROZEN = vendor/frozen/include
INCLUDES = -I$(BIN) -I$(FROZEN) -I$(DUCKDB_PREFIX)/include
# frozen builds its perfect hash during constant evaluation, and the default
# clang budget is nowhere near enough for 3881 stopwords.  (g++ spells this
# -fconstexpr-ops-limit.)
CONSTEXPR = -fconstexpr-steps=200000000
LIBS = -L$(DUCKDB_PREFIX)/lib -lduckdb

HEADERS = lookup.hpp candidates.hpp udfs.hpp frozen.hpp $(BIN)/constants.hpp

all: $(BIN)/lookup

$(BIN):
	mkdir -p $(BIN)

# Key sets and rates, generated at build time; no database access.  frozen
# needs them as constants, so they cannot be read at run time.
$(BIN)/constants.hpp: generate_constants.py udfs/converttoeuro.py udfs/filterstopwords.py | $(BIN)
	python3 generate_constants.py > $@

$(BIN)/lookup: bench_duckdb.cpp $(HEADERS) Makefile
	$(CXX) $(CXXFLAGS) $(CONSTEXPR) $(INCLUDES) $< $(LIBS) -o $@

run: $(BIN)/lookup
	./$(BIN)/lookup --db "$(DB)" $(ARGS)

clean:
	rm -f $(BIN)/lookup $(BIN)/constants.hpp

.PHONY: all run clean
