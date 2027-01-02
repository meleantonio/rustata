//! `cond()`, `inlist()` and `missing()` of several expressions over a block of rows.
//!
//! For one row these are jumps: only the arm that counts is computed. A block computes the
//! condition for all its rows first. An arm of plain arithmetic is then computed for the whole
//! block, which is cheaper than to pick rows, and a dearer one only for the rows that need it.

use std::ops::Range;

use super::*;

/// How deep `cond()` and the like may stand inside each other for blocks. Each level is a call
/// with a few buffers of a block; deeper expressions are computed row by row.
pub(super) const MAX_NESTING: usize = 12;

/// The values of a block, one buffer for each place of the stack.
pub(super) type BlockStack = [[f64; FLAT_BLOCK_LEN]; 8];

/// What the steps of a block read and write.
pub(super) struct BlockRun<'r, 'a> {
    pub(super) cols: &'r [&'r ColumnData],
    pub(super) ctx: &'r BoundEvalCtx<'a>,
    pub(super) sums: Option<&'r mut [RunningSumState]>,
    pub(super) stack: &'r mut BlockStack,
}

impl FlatOp {
    /// From this number of wanted rows on it is faster to compute this for a whole block.
    fn whole_from(self) -> usize {
        use UnaryMathFn::{Abs, Ceil, Exp, Floor, Int, InvLogit, Ln, Log10, Sign, Sqrt, Trunc};
        match self {
            // With vector instructions, or about as fast as rows are found.
            Self::UnaryMath(
                Abs | Ceil | Exp | Floor | Int | InvLogit | Ln | Log10 | Sign | Sqrt | Trunc,
            )
            | Self::Div => FLAT_BLOCK_LEN * 5 / 8,
            _ if self.is_cheap(false) => FLAT_BLOCK_LEN / 4,
            _ => usize::MAX,
        }
    }

    /// Whether a block computes this for a few rows too many faster than it picks rows.
    fn is_cheap(self, by_groups: bool) -> bool {
        match self {
            Self::RowNum | Self::NObs | Self::LagCol { .. } => !by_groups,
            Self::SubscriptCol(_)
            | Self::Ts(_)
            | Self::StrEq { .. }
            | Self::StrColMissing(_)
            | Self::RealStrCol(_)
            | Self::StrNum(_)
            | Self::NumFn { .. }
            | Self::Pow
            | Self::UnaryMath(_)
            | Self::Round2
            | Self::Mod
            | Self::RunningSum(_) => false,
            _ => true,
        }
    }
}

impl FlatBoundProg {
    /// Whether [`Self::exec_steps`] can take blocks of this program.
    pub(super) fn takes_blocks(&self) -> bool {
        self.max_stack <= 8 && self.nesting <= MAX_NESTING
    }

    /// See [`BoundNumExpr::whole_from`].
    pub(super) fn whole_from(&self) -> usize {
        if self.takes_blocks() {
            let whole_from = |op: &FlatOp| match *op {
                // To look for the row of one lag takes as long as a good part of a block.
                FlatOp::Ts(slot) if self.ts_refs[slot as usize].takes_blocks() => {
                    FLAT_BLOCK_LEN / 8
                }
                op => op.whole_from(),
            };
            (self.ops.iter().map(whole_from).max()).unwrap_or(usize::MAX)
        } else {
            usize::MAX
        }
    }

    /// `steps` for the rows of `chunk` for which `wanted` holds of `keys`. The values stand at
    /// `sp` of the stack afterwards, and what stands there for other rows means nothing. False
    /// if no row wants them: then nothing was computed.
    fn exec_part(
        &self,
        run: &mut BlockRun<'_, '_>,
        steps: Range<usize>,
        chunk: FlatChunk<'_>,
        (keys, wanted): (&[f64], impl Fn(f64) -> bool),
        sp: usize,
    ) -> bool {
        let len = keys.len();
        let count = keys.iter().filter(|&&key| wanted(key)).count();
        if count == 0 {
            return false;
        }
        let by_groups = run.ctx.by_ctx.is_some();
        let mut parts = self.ops[steps.clone()].iter();
        if count == len || parts.all(|op| op.is_cheap(by_groups)) {
            self.exec_steps(run, steps, chunk, len, sp);
            return true;
        }
        let mut rows = [0usize; FLAT_BLOCK_LEN];
        let mut places = [0usize; FLAT_BLOCK_LEN];
        let mut n = 0;
        for (i, &key) in keys.iter().enumerate() {
            rows[n] = chunk.row_at(i);
            places[n] = i;
            n += usize::from(wanted(key));
        }
        self.exec_steps(run, steps, FlatChunk::Rows(&rows[..n]), n, sp);
        // From behind, since no value has its place before the one where it stands.
        let values = &mut run.stack[sp];
        for from in (0..n).rev() {
            values[places[from]] = values[from];
        }
        true
    }

    /// Computes an arm of `cond()` for the rows whose condition is `wanted` and puts what it
    /// gives into `values`.
    fn exec_arm(
        &self,
        run: &mut BlockRun<'_, '_>,
        steps: Range<usize>,
        chunk: FlatChunk<'_>,
        (cond, wanted): (&[f64], impl Fn(f64) -> bool),
        values: &mut [f64],
        sp: usize,
    ) {
        if self.exec_part(run, steps, chunk, (cond, &wanted), sp) {
            for ((value, &new), &key) in values.iter_mut().zip(&run.stack[sp]).zip(cond) {
                *value = if wanted(key) { new } else { *value };
            }
        }
    }

    /// `cond()` whose branch is step `at` and whose condition stands at `sp`. Leaves the value
    /// there and returns the step behind it.
    pub(super) fn exec_cond(
        &self,
        run: &mut BlockRun<'_, '_>,
        at: usize,
        chunk: FlatChunk<'_>,
        len: usize,
        sp: usize,
    ) -> usize {
        let FlatOp::CondBranch {
            on_false,
            on_missing,
        } = self.ops[at]
        else {
            unreachable!("`cond()` begins with its branch");
        };
        let (if_true, on_false) = (at + 1, usize::from(on_false));
        let on_missing = usize::from(on_missing);
        // The true arm ends with a jump behind everything, and so does the false arm if there is
        // one for missing values.
        let FlatOp::Jump(end) = self.ops[on_false - 1] else {
            unreachable!("the first arm of `cond()` ends with a jump");
        };
        let end = usize::from(end);
        let has_missing_arm = on_missing != if_true;

        let mut cond = [0.0; FLAT_BLOCK_LEN];
        let mut values = [0.0; FLAT_BLOCK_LEN];
        cond[..len].copy_from_slice(&run.stack[sp][..len]);
        let (cond, values) = (&cond[..len], &mut values[..len]);
        if has_missing_arm {
            let some = |c| c != 0.0 && c <= MAX_STATA_DOUBLE;
            self.exec_arm(run, if_true..on_false - 1, chunk, (cond, some), values, sp);
            let none = |c| c == 0.0;
            self.exec_arm(
                run,
                on_false..on_missing - 1,
                chunk,
                (cond, none),
                values,
                sp,
            );
            let missing = |c| c > MAX_STATA_DOUBLE;
            self.exec_arm(run, on_missing..end, chunk, (cond, missing), values, sp);
        } else {
            let some = |c| c != 0.0;
            self.exec_arm(run, if_true..on_false - 1, chunk, (cond, some), values, sp);
            let none = |c| c == 0.0;
            self.exec_arm(run, on_false..end, chunk, (cond, none), values, sp);
        }
        run.stack[sp][..len].copy_from_slice(values);
        end
    }

    /// `inlist()` whose first item was compared by step `at` before now: the value looked for
    /// stands at `sp`, the first item behind it. Leaves 0 or 1 at `sp` and returns the step
    /// behind the list.
    pub(super) fn exec_in_list(
        &self,
        run: &mut BlockRun<'_, '_>,
        at: usize,
        chunk: FlatChunk<'_>,
        len: usize,
        sp: usize,
    ) -> usize {
        let FlatOp::InListMatch(target) = self.ops[at] else {
            unreachable!("`inlist()` compares its first item first");
        };
        let end = usize::from(target);
        let ends_item = |op: &FlatOp| matches!(op, FlatOp::InListMatch(t) if *t == target);
        let mut found = [0.0; FLAT_BLOCK_LEN];
        let found = &mut found[..len];
        compare(found, &run.stack[sp], &run.stack[sp + 1]);
        let mut next = at + 1;
        // The last step only says that nothing was found.
        while next < end - 1 {
            let item = next;
            next += 1 + self.ops[item..end]
                .iter()
                .position(ends_item)
                .expect("every item is compared");
            if let [FlatOp::Const(ci)] = self.ops[item..next - 1] {
                let constant = self.consts[usize::from(ci)];
                for (found, &value) in found.iter_mut().zip(&run.stack[sp]) {
                    *found = if value == constant { 1.0 } else { *found };
                }
            } else if self.exec_part(
                run,
                item..next - 1,
                chunk,
                (found, |found| found == 0.0),
                sp + 1,
            ) {
                compare(found, &run.stack[sp], &run.stack[sp + 1]);
            }
        }
        run.stack[sp][..len].copy_from_slice(found);
        end
    }

    /// `missing()` of several expressions, whose first one was tested by the step before `at`:
    /// its 0 or 1 stands at `sp`. Leaves 0 or 1 there and returns the step behind the last one.
    pub(super) fn exec_any_missing(
        &self,
        run: &mut BlockRun<'_, '_>,
        at: usize,
        chunk: FlatChunk<'_>,
        len: usize,
        sp: usize,
    ) -> usize {
        let FlatOp::ShortCircuitTruthy(target) = self.ops[at] else {
            unreachable!("`missing()` goes on after its first argument");
        };
        let end = usize::from(target);
        let ends_part = |op: &FlatOp| matches!(op, FlatOp::ShortCircuitTruthy(t) if *t == target);
        let mut found = [0.0; FLAT_BLOCK_LEN];
        let found = &mut found[..len];
        found.copy_from_slice(&run.stack[sp][..len]);
        let mut next = at + 1;
        while next < end {
            let part = next;
            let steps = self.ops[part..end].iter().position(ends_part);
            let steps = steps.map_or(part..end, |n| part..part + n);
            next = steps.end + 1;
            if self.exec_part(run, steps, chunk, (found, |found| found == 0.0), sp) {
                for (found, &new) in found.iter_mut().zip(&run.stack[sp]) {
                    *found = if new != 0.0 { 1.0 } else { *found };
                }
            }
        }
        run.stack[sp][..len].copy_from_slice(found);
        end
    }
}

/// Marks the rows where the two values are the same.
fn compare(found: &mut [f64], value: &[f64; FLAT_BLOCK_LEN], item: &[f64; FLAT_BLOCK_LEN]) {
    for ((found, value), item) in found.iter_mut().zip(value).zip(item) {
        *found = if value == item { 1.0 } else { *found };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A small generator of the test's own, so that every run tests the same expressions.
    struct Lots(u64);

    impl Lots {
        fn below(&mut self, bound: u64) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0 % bound
        }

        /// An expression with branches in branches, cheap and dear ones.
        fn expression(&mut self, depth: u64) -> String {
            const LEAVES: [&str; 16] = [
                "x", "k", "n", "b", "0", "1", "2.5", ".", ".a", ".z", "_n", "x[_n-1]", "k[_n+1]",
                "_N", "-1", "x",
            ];
            if depth == 0 {
                return LEAVES[self.below(16) as usize].to_string();
            }
            let inner = |lots: &mut Self| {
                let less = 1 + lots.below(depth);
                lots.expression(depth - less)
            };
            match self.below(16) {
                0..=3 => {
                    let args = [inner(self), inner(self), inner(self)];
                    format!("cond({})", args.join(", "))
                }
                4 | 5 => {
                    let args = [inner(self), inner(self), inner(self), inner(self)];
                    format!("cond({})", args.join(", "))
                }
                6..=8 => {
                    let args: Vec<_> = (0..2 + self.below(5)).map(|_| inner(self)).collect();
                    format!("inlist({})", args.join(", "))
                }
                9 | 10 => {
                    let args: Vec<_> = (0..2 + self.below(4)).map(|_| inner(self)).collect();
                    format!("missing({})", args.join(", "))
                }
                11 => format!("({} > {})", inner(self), inner(self)),
                12 => format!("({} + {})", inner(self), inner(self)),
                13 => format!("(ln({}) == {} | s == \"b\")", inner(self), inner(self)),
                14 => format!("max({}, x ^ 1.5, {})", inner(self), inner(self)),
                _ => format!("normal({}) * x[k]", inner(self)),
            }
        }
    }

    fn session() -> StataSession {
        let mut session = StataSession::new(std::env::temp_dir());
        session
            .run_script(
                "clear\nset obs 210\n\
                 generate byte k = mod(_n, 7) - 2\nreplace k = .b in 12\n\
                 generate double x = (_n - 40) / 4\nreplace x = . in 5\nreplace x = .z in 6\n\
                 generate int n = 3 * mod(_n, 40)\n\
                 generate float b = _n > 128\n\
                 generate str2 s = char(97 + mod(_n, 3))\n\
                 generate g = floor(_n / 9)\n",
            )
            .expect("data");
        session
    }

    /// `source` in blocks gives the bits that it gives row by row. Whether blocks take it.
    fn check(session: &StataSession, groups: &ByGroupContext, source: &str) -> bool {
        let expr = parse_expr(source).expect(source);
        let bound = BoundNumExpr::compile(&expr, session, None, false).expect(source);
        let BoundNumExpr::Flat(steps) = &bound else {
            return false;
        };
        for by_ctx in [None, Some(groups)] {
            let ctx = BoundEvalCtx {
                cols: ColumnView::All(session.dataset().variables()),
                n_obs: session.dataset().n_obs(),
                by_ctx,
                e_sample: None.into(),
            };
            let prep = steps.prepare_cols(&ctx);
            let row = |row: usize| steps.eval_prepared(&prep, &ctx, row).to_bits();
            for start in (0..ctx.n_obs).step_by(FLAT_BLOCK_LEN) {
                let mut out = [7.0; FLAT_BLOCK_LEN];
                let out = &mut out[..FLAT_BLOCK_LEN.min(ctx.n_obs - start)];
                steps.eval_block_prepared(&prep, &ctx, start, out);
                for (i, value) in out.iter().enumerate() {
                    assert_eq!(
                        value.to_bits(),
                        row(start + i),
                        "{source}, row {start} + {i}"
                    );
                }
            }
            let some: Vec<_> = (0..ctx.n_obs).filter(|row| row % 5 != 1).collect();
            for rows in some.chunks(FLAT_BLOCK_LEN) {
                let mut out = vec![7.0; rows.len()];
                steps.eval_rows_prepared(&prep, &ctx, rows, &mut out);
                for (value, &at) in out.iter().zip(rows) {
                    assert_eq!(value.to_bits(), row(at), "{source}, row {at} of some");
                }
            }
            if by_ctx.is_none() {
                for at in 0..ctx.n_obs {
                    let value = eval_expr(&expr, session, Some(at)).expect(source);
                    let value = value.as_num().expect(source).to_packed_double().raw();
                    assert_eq!(value.to_bits(), row(at), "{source}, row {at} alone");
                }
            }
        }
        steps.nesting > 0 && steps.takes_blocks()
    }

    #[test]
    fn branches_in_blocks_give_the_bits_of_single_rows() {
        let session = session();
        let groups = ["g".to_string()];
        let groups = ByGroupContext::from_contiguous_keys(&session, &groups).expect("groups");
        for source in [
            "cond(x > .5, k, 0)",
            "cond(b, 1, 0)",
            "cond(b, x, k, .c)",
            "cond(x, 1, 2, 3)",
            "cond(x, 1, 2)",
            "cond(k == 1, normal(x), 0)",
            "cond(k > 0, x ^ 1.5, ln(x), normal(k))",
            "inlist(k, 1, 3, 4)",
            "inlist(k, .b, 0)",
            "inlist(k, x, normal(x), 2)",
            "inlist(cond(b, k, n), inlist(n, 3, 6), 9)",
            "missing(x + 1, k * 2)",
            "missing(ln(x), s, k + n)",
            "missing(x, k, n, b, s, x, k, n, b, s)",
            "cond(k == 1, 1, cond(k == 2, 4, cond(k == 3, 9, x)))",
        ] {
            assert!(check(&session, &groups, source), "{source} not in blocks");
        }
        let mut lots = Lots(0x2545_F491_4F6C_DD1D);
        let mut blocks = 0;
        for _ in 0..1_500 {
            let source = lots.expression(4);
            blocks += usize::from(check(&session, &groups, &source));
        }
        assert!(blocks > 700, "only {blocks} expressions in blocks");
        // Too deep for blocks: row by row.
        let deep = (0..40).fold("x".to_string(), |inner, i| {
            format!("cond(n == {i}, {i}, {inner})")
        });
        assert!(!check(&session, &groups, &deep));
    }

    #[test]
    fn places_in_groups_in_blocks_give_the_bits_of_single_rows() {
        let session = session();
        // Groups of 9 rows, of 128 and 82 rows, of one row each, and all rows.
        for by in [&["g"][..], &["b"], &["n", "k"], &[]] {
            let by: Vec<_> = by.iter().map(ToString::to_string).collect();
            let groups = ByGroupContext::from_contiguous_keys(&session, &by).expect("groups");
            for source in [
                "_n",
                "_N",
                "_n == 1",
                "_n == _N",
                "_N - _n",
                "x[_n-1]",
                "x[_n+1]",
                "k[_n-3] * 2",
                "x - x[_n-1]",
                "x[_n+70] + n[_n-70]",
                "x[_n-209]",
                "x[_n+210]",
                "x[_n-2000000000]",
                "x[_n+2000000000]",
                "x[1]",
                "x / x[1]",
                "x[_N]",
                "x[k]",
                "b[n / 2]",
                "x[_N - _n + 1]",
            ] {
                check(&session, &groups, source);
            }
            for source in ["sum(x)", "sum(x * k) / _n", "sum(k) - sum(b)"] {
                check_sums(&session, &groups, source);
            }
        }
    }

    /// Running sums in blocks, which may start and end within a group, and row by row.
    fn check_sums(session: &StataSession, groups: &ByGroupContext, source: &str) {
        let expr = parse_expr(source).expect(source);
        let bound = BoundNumExpr::compile_with_running_sum(&expr, session, None, false);
        let (bound, slots) = bound.expect(source);
        let ctx = BoundEvalCtx {
            by_ctx: Some(groups),
            ..BoundEvalCtx::from_session(session)
        };
        let prep = bound.prepare_cols(&ctx);
        for len in [64, 50, 1] {
            let mut states = vec![RunningSumState::default(); slots];
            let mut single = states.clone();
            for start in (0..ctx.n_obs).step_by(len) {
                let mut out = vec![7.0; len.min(ctx.n_obs - start)];
                bound.eval_block_packed_with_sums(&prep, &ctx, Some(&mut states), start, &mut out);
                for (row, value) in (start..).zip(out) {
                    let mut alone = [7.0];
                    let rows = [row];
                    let sums = Some(&mut single[..]);
                    bound.eval_rows_packed_with_sums(&prep, &ctx, sums, &rows, &mut alone);
                    assert_eq!(value.to_bits(), alone[0].to_bits(), "{source}, row {row}");
                }
            }
        }
    }
}
