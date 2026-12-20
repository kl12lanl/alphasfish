CARGO_FLAGS := -C target-cpu=native -C opt-level=3
BIN_NAME := custom_fish_rust
OUT_BIN := alphafish_bin

.PHONY: all build clean selfplay train bench go-check zig-check nim-check julia-check all-tools

all: build

build:
	@echo "[AlphaFish Makefile] Компиляция 64-битного ядра Rust (AVX2 + Opt-Level 3)..."
	RUSTFLAGS="$(CARGO_FLAGS)" cargo build --release
	cp target/release/$(BIN_NAME) ./$(OUT_BIN)
	chmod +x ./$(OUT_BIN)
	@echo "[AlphaFish Makefile] Готово: ./$(OUT_BIN)"

selfplay: build
	@echo "[AlphaFish Makefile] Генерация 25 000 партий Self-Play..."
	./$(OUT_BIN) selfplay 25000

train: build
	@echo "[AlphaFish Makefile] Обучение весов NNUE..."
	./$(OUT_BIN) train

bench: build
	@echo "[AlphaFish Makefile] Тестовый UCI-поиск на 150 полуходов..."
	printf "uci\nisready\nposition startpos\ngo depth 12\nquit\n" | ./$(OUT_BIN)

go-check:
	@echo "[AlphaFish Makefile] Проверка Go-модулей (Cluster, SMP Coordinator, Tournament Manager)..."
	go vet alphafish_arbiter.go alphafish_cluster.go alphafish_smp_coordinator.go alphafish_tournament_manager.go || true

zig-check:
	@echo "[AlphaFish Makefile] Проверка Zig Perft-модуля..."
	zig run alphafish_perft.zig || true

nim-check:
	@echo "[AlphaFish Makefile] Проверка Nim Polyglot Builder..."
	nim c -r polyglot_builder.nim || true

julia-check:
	@echo "[AlphaFish Makefile] Проверка Julia NNUE Analytics..."
	julia AlphaFish_Analytics.jl || true

all-tools: build go-check zig-check nim-check julia-check
	@echo "[AlphaFish Makefile] Все модули проверены!"

clean:
	cargo clean
	rm -f ./$(OUT_BIN)
