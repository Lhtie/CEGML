"""Shared cvc5 query helpers; task-specific constraints live in task modules."""

def _smt_solver(script):
    """Load an SMT query through cvc5's Python API, without a CLI process."""
    import cvc5

    solver = cvc5.Solver()
    solver.setOption("incremental", "true")
    solver.setOption("produce-models", "true")
    solver.setOption("tlimit-per", "10000")
    parser = cvc5.InputParser(solver)
    parser.setStringInput(cvc5.InputLanguage.SMT_LIB_2_6,
                          "\n".join(script), "benchmark")
    symbols = parser.getSymbolManager()
    while True:
        command = parser.nextCommand()
        if command.isNull():
            break
        output = command.invoke(solver, symbols)
        if output and output.lstrip().startswith("(error"):
            raise RuntimeError("cvc5 query failed: " + output)
    terms = {str(term): term for term in symbols.getDeclaredTerms()}
    return solver, terms

def _smt_choice(disagreements, limit):
    """Ask cvc5 for indices of disagreements in an explicitly bounded domain."""
    if not disagreements or limit <= 0:
        return []
    from cvc5 import Kind

    count = max(disagreements) + 1
    solver, terms = _smt_solver([
        "(set-logic QF_LIA)", "(declare-const i Int)",
        f"(assert (and (<= 0 i) (< i {count})))",
        "(assert (or " + " ".join(f"(= i {j})" for j in disagreements) + "))",
    ])
    found = []
    for _ in range(min(limit, len(disagreements))):
        result = solver.checkSat()
        if result.isUnsat():
            break
        if not result.isSat():
            raise RuntimeError("cvc5 returned unknown: " + str(result))
        index = solver.getValue(terms["i"]).getIntegerValue()
        found.append(index)
        solver.assertFormula(solver.mkTerm(
            Kind.DISTINCT, terms["i"], solver.mkInteger(index)))
    return found

