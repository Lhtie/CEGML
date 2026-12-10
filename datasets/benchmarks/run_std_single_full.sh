#!/usr/bin/env bash
set -euo pipefail

# Run every selected domain once under std, single-inference CE, and full CE.
# Example: bash datasets/benchmarks/run_std_single_full.sh --conda-env cegml --mkey gpt-oss-api
# Preview: bash datasets/benchmarks/run_std_single_full.sh --dry-run
# One domain: bash datasets/benchmarks/run_std_single_full.sh --benchmarks scan

repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
cd "$repo_root"

python_bin=python3
conda_env=
model_key=gpt-oss
output_root=logs/benchmarks_std_single_full
run_seed=43
full_retries=3
rounds=10
rerun=1
train_size=0
ce_start_size=8
ce_batch_size=8
eval_batch_size=8
eval_size=
suite=all
dry_run=()
keep_going=()
domains=()
settings=()
all_domains=(cryptography list_functions instruction_induction scan ilp)

usage() {
    cat <<'HELP'
Usage: bash run_std_single_full.sh [OPTIONS]
  --benchmarks DOMAIN ...    Benchmarks to run (default: all five)
  --settings SETTING ...     std, single, full (default: all three)
  --python PATH              Python executable (default: python3)
  --conda-env NAME           Run Python inside the named Conda environment
  --mkey MODEL               Model alias (default: gpt-oss)
  --outdir PATH              Log root (default: logs/benchmarks_std_single_full)
  --seed N                   Random seed (default: 43)
  --rounds N                 Round budget (default: 10; 0: natural std schedule)
  --rerun N                  Independent runs per task/setting (default: 1)
  --full-retries N           Full-setting attempts per round (default: 3)
  --tot-train-size N         Training pool/budget (default: 0, task default)
  --ce-start-size N          CE initial examples (default: 8)
  --ce-batch-size N          Maximum CE per round (default: 8)
  --eval-batch-size N        Instruction eval judge batch (default: 8)
  --eval-size N              Explicitly cap eval (default: complete eval)
  --suite all|smoke          All active tasks or one per benchmark (default: all)
  --dry-run                  Print commands without running models
  --keep-going               Continue after failures
Domains: cryptography list_functions instruction_induction scan ilp
Default: all five domains, all active tasks, one run per task per setting.
Settings:
  std     scheduled train examples, single_inference, one attempt per round
  single  counterexamples, single_inference, one attempt per round
  full    counterexamples, agentic_reflection, up to --full-retries attempts per round
Shared: 10 rounds, seed 43, CE starts at 8 and adds at most 8 per round,
        default task training pools, complete eval, eval-judge batches of 8.
HELP
}

fail() { printf '%s\n' "$1" >&2; exit 2; }

while (($#)); do
    case "$1" in
        --benchmarks|--task)
            shift
            count=0
            while (($#)) && [[ "$1" != -* ]]; do
                case "$1" in
                    cryptography|list_functions|instruction_induction|scan|ilp)
                        if [[ " ${domains[*]} " != *" $1 "* ]]; then domains+=("$1"); fi ;;
                    *) fail "Unknown benchmark: $1" ;;
                esac
                count=$((count+1))
                shift
            done
            if ((count == 0)); then fail '--benchmarks requires at least one benchmark'; fi ;;
        --settings)
            shift
            count=0
            while (($#)) && [[ "$1" != -* ]]; do
                case "$1" in
                    std|single|full)
                        if [[ " ${settings[*]} " != *" $1 "* ]]; then settings+=("$1"); fi ;;
                    *) fail "Unknown setting: $1" ;;
                esac
                count=$((count+1))
                shift
            done
            if ((count == 0)); then fail '--settings requires at least one setting'; fi ;;
        cryptography|list_functions|instruction_induction|scan|ilp)
            if [[ " ${domains[*]} " != *" $1 "* ]]; then domains+=("$1"); fi
            shift ;;
        --python|--conda-env|--mkey|--outdir|--seed|--rounds|--rerun|--full-retries|--tot-train-size|--ce-start-size|--ce-batch-size|--eval-batch-size|--eval-size|--suite)
            if (($# < 2)) || [[ "$2" == --* ]]; then fail "Missing value for $1"; fi
            case "$1" in
                --python) python_bin=$2 ;;
                --conda-env) conda_env=$2 ;;
                --mkey) model_key=$2 ;;
                --outdir) output_root=$2 ;;
                --seed) run_seed=$2 ;;
                --rounds) rounds=$2 ;;
                --rerun) rerun=$2 ;;
                --full-retries) full_retries=$2 ;;
                --tot-train-size) train_size=$2 ;;
                --ce-start-size) ce_start_size=$2 ;;
                --ce-batch-size) ce_batch_size=$2 ;;
                --eval-batch-size) eval_batch_size=$2 ;;
                --eval-size) eval_size=$2 ;;
                --suite) suite=$2 ;;
            esac
            shift 2 ;;
        --dry-run) dry_run=(--dry-run); shift ;;
        --keep-going) keep_going=(--keep-going); shift ;;
        -h|--help) usage; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done

if ((${#domains[@]} == 0)); then domains=("${all_domains[@]}"); fi
if ((${#settings[@]} == 0)); then settings=(std single full); fi
[[ "$suite" == all || "$suite" == smoke ]] || fail '--suite must be all or smoke'
for value in "$full_retries" "$rerun" "$ce_start_size" "$ce_batch_size" "$eval_batch_size"; do
    [[ "$value" =~ ^[1-9][0-9]*$ ]] || fail 'Retry, rerun and batch counts must be positive integers'
done
[[ "$rounds" =~ ^(0|[1-9][0-9]*)$ ]] || fail '--rounds must be a nonnegative integer'
for value in "$run_seed" "$train_size"; do
    [[ "$value" =~ ^-?(0|[1-9][0-9]*)$ ]] || fail 'Seed and train size must be integers'
done
if [[ -n "$eval_size" ]]; then
    [[ "$eval_size" =~ ^(0|[1-9][0-9]*)$ ]] || fail '--eval-size must be a nonnegative integer'
fi
python_command=("$python_bin")
if [[ -n "$conda_env" ]]; then
    python_command=(conda run --no-capture-output -n "$conda_env" "$python_bin")
fi

failures=()
for domain in "${domains[@]}"; do
    for setting in "${settings[@]}"; do
        mode=ce
        reasoning_mode=single_inference
        retries=1
        case "$setting" in
            std) mode=std ;;
            full) reasoning_mode=agentic_reflection; retries=$full_retries ;;
        esac
        extra=(--tot_train_size "$train_size" --rounds "$rounds" --rerun "$rerun" --seed "$run_seed"
               --ce_start_size "$ce_start_size" --ce_batch_size "$ce_batch_size" --eval_batch_size "$eval_batch_size"
               --reasoning_mode "$reasoning_mode" --retries "$retries")
        if [[ -n "$eval_size" ]]; then extra+=(--eval_size "$eval_size"); fi
        printf 'Running domain=%s setting=%s suite=%s model=%s\n' "$domain" "$setting" "$suite" "$model_key"
        if "${python_command[@]}" -m benchmarks.run_suite \
            --runner icl_gen --suite "$suite" --task "$domain" --mode "$mode" \
            --mkey "$model_key" --outdir "$output_root/$setting" \
            --manifest "$output_root/manifests/$model_key/${suite}_${domain}_${setting}_seed${run_seed}.json" \
            "${dry_run[@]}" "${keep_going[@]}" -- "${extra[@]}"; then
            continue
        fi
        failures+=("$domain/$setting")
        if ((${#keep_going[@]} == 0)); then exit 1; fi
    done
done

if ((${#failures[@]})); then
    printf 'Failed domain/setting: %s\n' "${failures[@]}" >&2
    exit 1
fi
