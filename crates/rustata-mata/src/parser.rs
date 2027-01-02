//! Mata parser.
//!
//! Builds [`crate::ast`] trees from [`crate::lexer`] tokens and reports
//! malformed source as span-annotated [`ParseError`]s that convert into
//! [`crate::MataError::Syntax`] (`_rc = 3000`).
//!
//! Entry points:
//!
//! - [`parse_program`]: a `mata` block or `.mata` file (functions, structs, classes, `mata`
//!   directives, and top-level statements), stopping at the first error;
//! - [`parse_program_recovering`]: the same, but resynchronizing at statement boundaries so
//!   every error in the source is reported alongside the items that did parse;
//! - [`parse_expr`] and [`parse_stmt`] for single expressions and function-body statements;
//! - `*_with` variants taking [`ParseOptions`].
//!
//! Expressions use a Pratt parser driven by [`BinaryOp::binding_power`] and the prefix and
//! postfix binding powers in [`crate::ast`], whose module documentation records the operator
//! table. Statement-level rules that StataNow 19.5 enforces at compile time (and that the
//! parser enforces too, so `capture mata: ...` observes `_rc = 3000` in the same places):
//!
//! - a statement ends at `;`, a newline, or the end of input, but not at `}`:
//!   `{ x = 1 }` is an error while `{ x = 1; }` is fine;
//! - `else` may follow its `if` statement on the next line, but `if (c) x = 1 else x = 2` is
//!   an error;
//! - `return` takes no value or a parenthesized one: `return(x)` and `return (x)`, never
//!   `return x`;
//! - a `for` loop needs a condition (`for (;;)` is an error) but its init and step are
//!   optional;
//! - declarations, `pragma`, `goto`, labels, and `return` appear only inside function bodies,
//!   and `break`/`continue` only inside loops;
//! - `()` is not an expression, unary `+` does not exist, and postfix `++`/`--` follow only a
//!   bare variable name (`++X[1]` is fine, `X[1]++` is not);
//! - struct and class members are separated by newlines only (`;` is an error there), and
//!   structs cannot `extends`;
//! - top-level functions take no storage modifiers (`static real scalar f()` is an error).

pub use crate::ast::ParseError;
use crate::ast::{
    ASSIGN_BINDING_POWER, Access, AssignOp, BinaryOp, Block, ClassDef, ClassMember, Directive,
    ElType, Expr, ExprKind, FieldDecl, FunctionDef, Ident, IncDecOp, Item, ItemKind, Lvalue,
    LvalueKind, MemberDeclarator, MemberModifier, NEG_BINDING_POWER, NOT_BINDING_POWER, OrgType,
    PREFIX_BINDING_POWER, Param, PointerTarget, Position, PragmaKind, Program, Span, Stmt,
    StmtKind, StructDef, Subscript, TERNARY_BINDING_POWER, TRANSPOSE_BINDING_POWER, TypeSpec,
    UnaryOp, VarDecl,
};
use crate::lexer::{Keyword, Token, TokenKind, lex_recovering};

/// Opt-in syntax beyond what StataNow 19.5 accepts.
///
/// The default ([`ParseOptions::stata`]) matches Stata: each of these forms is a syntax error
/// (`_rc = 3000`) there, verified by black-box probes. [`ParseOptions::extended`] accepts them
/// for callers that want C-style conveniences.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ParseOptions {
    /// Accept `x += y`, `x -= y`, `x *= y`, and `x /= y`.
    pub compound_assignment: bool,
    /// Accept unary `+x`.
    pub unary_plus: bool,
    /// Accept a `for` loop without a condition (`for (;;)`).
    pub empty_for_condition: bool,
    /// Read `date()` as the function of that name below version 10, as Stata does with code
    /// that it compiles under such a version. This is not a matter of syntax.
    pub old_date: bool,
}

impl ParseOptions {
    /// Exactly the syntax StataNow 19.5 accepts (the default).
    #[must_use]
    pub const fn stata() -> Self {
        Self {
            compound_assignment: false,
            unary_plus: false,
            empty_for_condition: false,
            old_date: false,
        }
    }

    /// Stata syntax plus compound assignment, unary plus, and condition-less `for` loops.
    #[must_use]
    pub const fn extended() -> Self {
        Self {
            compound_assignment: true,
            unary_plus: true,
            empty_for_condition: true,
            old_date: false,
        }
    }
}

/// Result of [`parse_program_recovering`]: the items that parsed plus every diagnostic, in
/// source order.
#[derive(Debug, Clone, PartialEq)]
pub struct ParseOutput {
    pub program: Program,
    pub errors: Vec<ParseError>,
}

/// Parse a `mata` block or `.mata` file, failing on the first error.
pub fn parse_program(src: impl AsRef<[u8]>) -> Result<Program, ParseError> {
    parse_program_with(src, ParseOptions::stata())
}

/// [`parse_program`] with explicit [`ParseOptions`].
pub fn parse_program_with(
    src: impl AsRef<[u8]>,
    options: ParseOptions,
) -> Result<Program, ParseError> {
    let output = run_program(src.as_ref(), options, false);
    match output.errors.into_iter().next() {
        Some(err) => Err(err),
        None => Ok(output.program),
    }
}

/// Parse a program, recovering from errors at statement boundaries.
#[must_use]
pub fn parse_program_recovering(src: impl AsRef<[u8]>) -> ParseOutput {
    parse_program_recovering_with(src, ParseOptions::stata())
}

/// [`parse_program_recovering`] with explicit [`ParseOptions`].
#[must_use]
pub fn parse_program_recovering_with(src: impl AsRef<[u8]>, options: ParseOptions) -> ParseOutput {
    run_program(src.as_ref(), options, true)
}

/// Parse a single expression (the whole input, which may end with newlines or `;`).
pub fn parse_expr(src: impl AsRef<[u8]>) -> Result<Expr, ParseError> {
    parse_expr_with(src, ParseOptions::stata())
}

/// [`parse_expr`] with explicit [`ParseOptions`].
pub fn parse_expr_with(src: impl AsRef<[u8]>, options: ParseOptions) -> Result<Expr, ParseError> {
    let mut parser = Parser::new(src.as_ref(), options, false)?;
    let expr = parser.expr(0)?;
    parser.finish()?;
    Ok(expr)
}

/// Parse a single statement as it would appear in a function body (outside any loop), so
/// declarations, `return`, and `pragma` are accepted.
pub fn parse_stmt(src: impl AsRef<[u8]>) -> Result<Stmt, ParseError> {
    parse_stmt_with(src, ParseOptions::stata())
}

/// [`parse_stmt`] with explicit [`ParseOptions`].
pub fn parse_stmt_with(src: impl AsRef<[u8]>, options: ParseOptions) -> Result<Stmt, ParseError> {
    let mut parser = Parser::new(src.as_ref(), options, false)?;
    parser.in_function = true;
    parser.skip_separators();
    let stmt = parser.stmt()?;
    parser.finish()?;
    Ok(stmt)
}

/// `true` when `src` stops inside an unfinished statement or definition, so interactive Mata
/// would read another line before running it: an unclosed bracket, brace, or `/* */` comment,
/// a trailing operator, or a function header, `if (...)`, or loop header without its body.
/// Input that is complete (or wrong before its end) is `false`.
#[must_use]
pub fn is_incomplete(src: impl AsRef<[u8]>) -> bool {
    let src = src.as_ref();
    let (tokens, lex_errors) = lex_recovering(src);
    if let Some(err) = lex_errors.first() {
        return err
            .message
            .starts_with(crate::lexer::UNTERMINATED_BLOCK_COMMENT);
    }
    let mut parser = Parser::from_tokens(src, tokens, ParseOptions::stata(), false);
    let _ = parser.program();
    !parser.errors.is_empty() && parser.at(&TokenKind::Eof)
}

fn run_program(src: &[u8], options: ParseOptions, recover: bool) -> ParseOutput {
    let (tokens, lex_errors) = lex_recovering(src);
    let mut parser = Parser::from_tokens(src, tokens, options, recover);
    let program = parser.program();
    let mut errors = lex_errors;
    errors.append(&mut parser.errors);
    errors.sort_by_key(|err| err.span.start.offset);
    ParseOutput { program, errors }
}

type PResult<T> = Result<T, ParseError>;

const ROWJOIN_BINDING_POWER: u8 = 6;

/// Maximum depth of nested expressions, statements, and pointer types.
///
/// Deeper input is a [`ParseError`] instead of a stack overflow. Each parenthesis, call or
/// subscript, prefix operator, tighter-binding right operand, conditional or assignment in a
/// chain, and nested statement is one level; `else if` chains and runs of `-` after `^` are read
/// iteratively and do not count. Measured on debug builds, 2 MiB test threads overflow only
/// past ~200 levels on the most expensive path (nested subscripts), so 128 leaves headroom while
/// staying far above what hand-written Mata needs.
pub const MAX_NESTING: u32 = 128;

struct Parser<'src> {
    src: &'src [u8],
    tokens: Vec<Token>,
    pos: usize,
    options: ParseOptions,
    recover: bool,
    errors: Vec<ParseError>,
    /// Inside a function body: declarations, `return`, `pragma`, `goto`, and labels allowed.
    in_function: bool,
    /// Number of enclosing loops (`break`/`continue` need at least one).
    loop_depth: u32,
    /// Number of enclosing `{ }` blocks (error recovery stops before their `}`).
    block_depth: u32,
    /// Inside call arguments or `[i, j]` subscripts, where `,` separates rather than joins.
    no_comma: bool,
    /// Current recursion depth (see [`MAX_NESTING`]).
    nesting: u32,
}

fn binary_op(kind: &TokenKind, no_comma: bool) -> Option<BinaryOp> {
    Some(match kind {
        TokenKind::Caret => BinaryOp::Pow,
        TokenKind::ColonCaret => BinaryOp::ColonPow,
        TokenKind::Slash => BinaryOp::Div,
        TokenKind::ColonSlash => BinaryOp::ColonDiv,
        TokenKind::Hash => BinaryOp::Kron,
        TokenKind::Star => BinaryOp::Mul,
        TokenKind::ColonStar => BinaryOp::ColonMul,
        TokenKind::Minus => BinaryOp::Sub,
        TokenKind::ColonMinus => BinaryOp::ColonSub,
        TokenKind::Plus => BinaryOp::Add,
        TokenKind::ColonPlus => BinaryOp::ColonAdd,
        TokenKind::NotEq => BinaryOp::Ne,
        TokenKind::ColonNotEq => BinaryOp::ColonNe,
        TokenKind::Gt => BinaryOp::Gt,
        TokenKind::ColonGt => BinaryOp::ColonGt,
        TokenKind::Lt => BinaryOp::Lt,
        TokenKind::ColonLt => BinaryOp::ColonLt,
        TokenKind::Le => BinaryOp::Le,
        TokenKind::ColonLe => BinaryOp::ColonLe,
        TokenKind::Ge => BinaryOp::Ge,
        TokenKind::ColonGe => BinaryOp::ColonGe,
        TokenKind::EqEq => BinaryOp::Eq,
        TokenKind::ColonEqEq => BinaryOp::ColonEq,
        TokenKind::Amp | TokenKind::AmpAmp => BinaryOp::And,
        TokenKind::ColonAmp => BinaryOp::ColonAnd,
        TokenKind::Pipe | TokenKind::PipePipe => BinaryOp::Or,
        TokenKind::ColonPipe => BinaryOp::ColonOr,
        TokenKind::DotDot => BinaryOp::RowRange,
        TokenKind::Comma if !no_comma => BinaryOp::ColJoin,
        TokenKind::ColonColon => BinaryOp::ColRange,
        TokenKind::Backslash => BinaryOp::RowJoin,
        _ => return None,
    })
}

const fn assign_op(kind: &TokenKind) -> Option<AssignOp> {
    match kind {
        TokenKind::Assign => Some(AssignOp::Assign),
        TokenKind::PlusAssign => Some(AssignOp::AddAssign),
        TokenKind::MinusAssign => Some(AssignOp::SubAssign),
        TokenKind::StarAssign => Some(AssignOp::MulAssign),
        TokenKind::SlashAssign => Some(AssignOp::DivAssign),
        _ => None,
    }
}

const fn orgtype_of(keyword: Keyword) -> Option<OrgType> {
    match keyword {
        Keyword::Scalar => Some(OrgType::Scalar),
        Keyword::Vector => Some(OrgType::Vector),
        Keyword::RowVector => Some(OrgType::RowVector),
        Keyword::ColVector => Some(OrgType::ColVector),
        Keyword::Matrix => Some(OrgType::Matrix),
        _ => None,
    }
}

impl<'src> Parser<'src> {
    fn new(src: &'src [u8], options: ParseOptions, recover: bool) -> PResult<Self> {
        let (tokens, mut errors) = lex_recovering(src);
        if !errors.is_empty() {
            return Err(errors.swap_remove(0));
        }
        Ok(Self::from_tokens(src, tokens, options, recover))
    }

    fn from_tokens(
        src: &'src [u8],
        tokens: Vec<Token>,
        options: ParseOptions,
        recover: bool,
    ) -> Self {
        Self {
            src,
            tokens,
            pos: 0,
            options,
            recover,
            errors: Vec::new(),
            in_function: false,
            loop_depth: 0,
            block_depth: 0,
            no_comma: false,
            nesting: 0,
        }
    }

    // ---------------------------------------------------------------------------------------
    // Token cursor
    // ---------------------------------------------------------------------------------------

    fn peek(&self) -> &Token {
        &self.tokens[self.pos.min(self.tokens.len() - 1)]
    }

    fn kind(&self) -> &TokenKind {
        &self.peek().kind
    }

    fn nth_kind(&self, n: usize) -> &TokenKind {
        &self.tokens[(self.pos + n).min(self.tokens.len() - 1)].kind
    }

    fn at(&self, kind: &TokenKind) -> bool {
        self.kind() == kind
    }

    fn at_keyword(&self, keyword: Keyword) -> bool {
        *self.kind() == TokenKind::Keyword(keyword)
    }

    fn bump(&mut self) -> Token {
        let token = self.peek().clone();
        if token.kind != TokenKind::Eof {
            self.pos += 1;
        }
        token
    }

    fn eat(&mut self, kind: &TokenKind) -> bool {
        if self.at(kind) {
            self.bump();
            true
        } else {
            false
        }
    }

    fn eat_keyword(&mut self, keyword: Keyword) -> bool {
        self.eat(&TokenKind::Keyword(keyword))
    }

    /// End of the most recently consumed token.
    fn prev_end(&self) -> Position {
        if self.pos == 0 {
            self.peek().span.start
        } else {
            self.tokens[self.pos - 1].span.end
        }
    }

    fn span_from(&self, start: Position) -> Span {
        Span::new(start, self.prev_end())
    }

    fn start(&self) -> Position {
        self.peek().span.start
    }

    fn error_here(&self, message: impl Into<String>) -> ParseError {
        ParseError::new(message, self.peek().span)
    }

    fn expect(&mut self, kind: &TokenKind, context: &str) -> PResult<Token> {
        if self.at(kind) {
            Ok(self.bump())
        } else {
            Err(self.error_here(format!(
                "expected `{}` {context}, found {}",
                kind.punct().unwrap_or("?"),
                self.kind()
            )))
        }
    }

    /// Expect the closing delimiter of a construct opened at `open`.
    fn expect_close(&mut self, kind: &TokenKind, open: &Token) -> PResult<Token> {
        if self.at(kind) {
            return Ok(self.bump());
        }
        let close = kind.punct().unwrap_or("?");
        let opener = open.kind.punct().unwrap_or("?");
        let found = self.kind().clone();
        Err(ParseError::new(
            format!(
                "expected `{close}` to close `{opener}` opened at line {}, column {}, found {found}",
                open.span.start.line, open.span.start.column
            ),
            self.peek().span,
        ))
    }

    fn expect_ident(&mut self, what: &str) -> PResult<Ident> {
        if let TokenKind::Ident(name) = self.kind() {
            let name = name.clone();
            let token = self.bump();
            Ok(Ident::new(name, token.span))
        } else {
            Err(self.error_here(format!("expected {what}, found {}", self.kind())))
        }
    }

    fn at_contextual(&self, word: &str) -> bool {
        matches!(self.kind(), TokenKind::Ident(name) if name == word)
    }

    fn skip_newlines(&mut self) {
        while self.at(&TokenKind::Newline) {
            self.bump();
        }
    }

    fn skip_separators(&mut self) {
        while matches!(self.kind(), TokenKind::Newline | TokenKind::Semicolon) {
            self.bump();
        }
    }

    fn finish(&mut self) -> PResult<()> {
        self.skip_separators();
        if self.at(&TokenKind::Eof) {
            Ok(())
        } else {
            Err(self.error_here(format!("unexpected {} after the end", self.kind())))
        }
    }

    /// Skip to the next statement boundary after an error, always making progress.
    ///
    /// A `{` skipped on the way opens a body that is skipped whole (through its matching
    /// `}`), so a malformed function header does not spill its body into the top level. The
    /// `}` closing the enclosing block is left for the block parser.
    fn synchronize(&mut self, before: usize) {
        let mut braces = 0u32;
        loop {
            match self.kind() {
                TokenKind::Eof => break,
                TokenKind::LBrace => {
                    braces += 1;
                    self.bump();
                }
                TokenKind::RBrace if braces > 0 => {
                    braces -= 1;
                    self.bump();
                    if braces == 0 {
                        break;
                    }
                }
                TokenKind::RBrace if self.block_depth > 0 && self.pos > before => break,
                TokenKind::Newline | TokenKind::Semicolon if braces == 0 => {
                    self.bump();
                    break;
                }
                _ => {
                    self.bump();
                }
            }
        }
        if self.pos == before {
            self.bump();
        }
    }

    /// After a malformed definition header, skip the `{ ... }` body on the following lines so
    /// its statements are not re-parsed (and re-reported) as top-level code.
    fn skip_orphan_body(&mut self) {
        let mut n = 0;
        while *self.nth_kind(n) == TokenKind::Newline {
            n += 1;
        }
        if *self.nth_kind(n) != TokenKind::LBrace {
            return;
        }
        self.pos += n;
        let mut braces = 0u32;
        loop {
            match self.kind() {
                TokenKind::Eof => return,
                TokenKind::LBrace => braces += 1,
                TokenKind::RBrace => {
                    braces -= 1;
                    if braces == 0 {
                        self.bump();
                        return;
                    }
                }
                _ => {}
            }
            self.bump();
        }
    }

    fn with_no_comma<T>(
        &mut self,
        no_comma: bool,
        f: impl FnOnce(&mut Self) -> PResult<T>,
    ) -> PResult<T> {
        let saved = std::mem::replace(&mut self.no_comma, no_comma);
        let result = f(self);
        self.no_comma = saved;
        result
    }

    /// Run `f` one nesting level deeper, failing cleanly past [`MAX_NESTING`].
    fn nested<T>(&mut self, f: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<T> {
        if self.nesting >= MAX_NESTING {
            return Err(self.too_deep());
        }
        self.nesting += 1;
        let result = f(self);
        self.nesting -= 1;
        result
    }

    fn too_deep(&self) -> ParseError {
        self.error_here(format!(
            "nested too deeply (more than {MAX_NESTING} levels of expressions or blocks)"
        ))
    }

    fn in_loop<T>(&mut self, f: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<T> {
        self.loop_depth += 1;
        let result = f(self);
        self.loop_depth -= 1;
        result
    }

    fn in_function_body<T>(&mut self, f: impl FnOnce(&mut Self) -> PResult<T>) -> PResult<T> {
        let saved = (self.in_function, self.loop_depth);
        self.in_function = true;
        self.loop_depth = 0;
        let result = f(self);
        (self.in_function, self.loop_depth) = saved;
        result
    }

    // ---------------------------------------------------------------------------------------
    // Program and items
    // ---------------------------------------------------------------------------------------

    fn program(&mut self) -> Program {
        let start = self.start();
        let mut items = Vec::new();
        loop {
            self.skip_separators();
            if self.at(&TokenKind::Eof) {
                break;
            }
            let before = self.pos;
            match self.item() {
                Ok(item) => items.push(item),
                Err(err) => {
                    self.errors.push(err);
                    if !self.recover {
                        break;
                    }
                    let definition = matches!(
                        self.tokens[before].kind,
                        TokenKind::Keyword(keyword)
                            if keyword.starts_type() || keyword == Keyword::Function
                    );
                    self.synchronize(before);
                    if definition {
                        self.skip_orphan_body();
                    }
                }
            }
        }
        let end = self.peek().span.end;
        Program {
            items,
            span: Span::new(start, end),
        }
    }

    /// `struct name {` / `class name [extends p] {` (rather than a `struct name` type).
    fn at_aggregate_definition(&self) -> bool {
        if !matches!(self.nth_kind(1), TokenKind::Ident(_)) {
            return false;
        }
        let mut n = 2;
        while *self.nth_kind(n) == TokenKind::Newline {
            n += 1;
        }
        matches!(self.nth_kind(n), TokenKind::LBrace)
            || matches!(self.nth_kind(2), TokenKind::Ident(word) if word == "extends")
    }

    fn item(&mut self) -> PResult<Item> {
        let start = self.start();
        let kind = match self.kind().clone() {
            TokenKind::Keyword(Keyword::Struct) if self.at_aggregate_definition() => {
                ItemKind::Struct(self.struct_def()?)
            }
            TokenKind::Keyword(Keyword::Class) if self.at_aggregate_definition() => {
                ItemKind::Class(self.class_def()?)
            }
            TokenKind::Keyword(Keyword::Mata) => ItemKind::Directive(self.directive()?),
            TokenKind::Keyword(keyword)
                if keyword.starts_type() || keyword == Keyword::Function =>
            {
                ItemKind::Function(Box::new(self.function_def()?))
            }
            TokenKind::Keyword(
                keyword @ (Keyword::Static
                | Keyword::Public
                | Keyword::Private
                | Keyword::Protected
                | Keyword::Virtual),
            ) => {
                return Err(self.error_here(format!(
                    "`{}` is only valid on class members",
                    keyword.as_str()
                )));
            }
            _ => ItemKind::Stmt(self.stmt()?),
        };
        Ok(Item {
            kind,
            span: self.span_from(start),
        })
    }

    fn directive(&mut self) -> PResult<Directive> {
        let start = self.start();
        self.bump();
        if matches!(self.kind(), TokenKind::Colon) {
            return Err(self.error_here(
                "`mata:` cannot appear inside Mata source; pass only the block's contents",
            ));
        }
        let mut first: Option<Span> = None;
        let mut last: Option<Span> = None;
        while !matches!(
            self.kind(),
            TokenKind::Newline | TokenKind::Semicolon | TokenKind::Eof
        ) {
            let token = self.bump();
            first.get_or_insert(token.span);
            last = Some(token.span);
        }
        let (Some(first), Some(last)) = (first, last) else {
            return Err(ParseError::new(
                "expected a command after `mata` (for example `mata clear`)",
                self.span_from(start),
            ));
        };
        let text = String::from_utf8_lossy(
            self.src
                .get(first.start.offset..last.end.offset)
                .unwrap_or_default(),
        )
        .into_owned();
        let command = text.split_whitespace().next().unwrap_or("").to_string();
        let span = self.span_from(start);
        self.terminator()?;
        Ok(Directive {
            command,
            text,
            span,
        })
    }

    fn function_def(&mut self) -> PResult<FunctionDef> {
        let start = self.start();
        let return_type = self.type_spec()?;
        let function_keyword = self.eat_keyword(Keyword::Function);
        self.skip_newlines();
        let first = self.expect_ident("a function name")?;
        let (class, name) = if self.eat(&TokenKind::ColonColon) {
            let method = self.expect_ident("a method name after `::`")?;
            (Some(first), method)
        } else {
            (None, first)
        };
        if !self.at(&TokenKind::LParen) {
            let message = if function_keyword || class.is_some() {
                format!("expected `(` after function name, found {}", self.kind())
            } else {
                "variable declarations are only allowed inside function bodies".to_string()
            };
            return Err(ParseError::new(message, self.span_from(start)));
        }
        let params = self.params()?;
        self.skip_newlines();
        let body = self.in_function_body(|p| {
            if p.at(&TokenKind::LBrace) {
                p.block()
            } else {
                let body_start = p.start();
                let stmt = p.body_stmt("a function body")?;
                Ok(Block {
                    stmts: vec![stmt],
                    span: p.span_from(body_start),
                })
            }
        })?;
        Ok(FunctionDef {
            return_type,
            function_keyword,
            class,
            name,
            params,
            body,
            span: self.span_from(start),
        })
    }

    /// `( [param {, param}] [| param {, param}] )`.
    fn params(&mut self) -> PResult<Vec<Param>> {
        let open = self.expect(&TokenKind::LParen, "to open the parameter list")?;
        let mut params = Vec::new();
        if self.eat(&TokenKind::RParen) {
            return Ok(params);
        }
        let mut optional = false;
        loop {
            if self.at(&TokenKind::Pipe) {
                if optional {
                    return Err(self.error_here("a parameter list may contain only one `|`"));
                }
                self.bump();
                optional = true;
            }
            let start = self.start();
            let ty = self.type_spec()?;
            let name = self.expect_ident("a parameter name")?;
            params.push(Param {
                ty,
                name,
                optional,
                span: self.span_from(start),
            });
            match self.kind() {
                TokenKind::Comma => {
                    self.bump();
                }
                TokenKind::Pipe => {}
                _ => {
                    self.expect_close(&TokenKind::RParen, &open)?;
                    return Ok(params);
                }
            }
        }
    }

    /// An optional type: `[eltype] [orgtype]`.
    fn type_spec(&mut self) -> PResult<Option<TypeSpec>> {
        let start = self.start();
        let simple = match self.kind() {
            TokenKind::Keyword(Keyword::Transmorphic) => Some(ElType::Transmorphic),
            TokenKind::Keyword(Keyword::Numeric) => Some(ElType::Numeric),
            TokenKind::Keyword(Keyword::Real) => Some(ElType::Real),
            TokenKind::Keyword(Keyword::Complex) => Some(ElType::Complex),
            TokenKind::Keyword(Keyword::String) => Some(ElType::String),
            TokenKind::Keyword(Keyword::Void) => Some(ElType::Void),
            _ => None,
        };
        let eltype = if simple.is_some() {
            self.bump();
            simple
        } else if self.eat_keyword(Keyword::Pointer) {
            // Black-box Stata 19.5: `pointer()` is the same type as `pointer`.
            let target = if !self.at(&TokenKind::LParen) {
                None
            } else if *self.nth_kind(1) == TokenKind::RParen {
                self.bump();
                self.bump();
                None
            } else {
                Some(Box::new(self.pointer_target()?))
            };
            Some(ElType::Pointer(target))
        } else if self.eat_keyword(Keyword::Struct) {
            Some(ElType::Struct(self.expect_ident("a struct name")?))
        } else if self.eat_keyword(Keyword::Class) {
            Some(ElType::Class(self.expect_ident("a class name")?))
        } else {
            None
        };
        let orgtype = match self.kind() {
            TokenKind::Keyword(keyword) => orgtype_of(*keyword),
            _ => None,
        };
        if orgtype.is_some() {
            self.bump();
        }
        if eltype.is_none() && orgtype.is_none() {
            return Ok(None);
        }
        Ok(Some(TypeSpec {
            eltype,
            orgtype,
            span: self.span_from(start),
        }))
    }

    fn pointer_target(&mut self) -> PResult<PointerTarget> {
        let open = self.bump();
        let ty = self.nested(Self::type_spec)?;
        let function = self.eat_keyword(Keyword::Function);
        if ty.is_none() && !function {
            return Err(self.error_here(format!(
                "expected a type or `function` inside `pointer(...)`, found {}",
                self.kind()
            )));
        }
        self.expect_close(&TokenKind::RParen, &open)?;
        Ok(PointerTarget {
            ty,
            function,
            span: self.span_from(open.span.start),
        })
    }

    fn struct_def(&mut self) -> PResult<StructDef> {
        let start = self.start();
        self.bump();
        let name = self.expect_ident("a struct name")?;
        if self.at_contextual("extends") {
            return Err(
                self.error_here("a struct cannot use `extends`; only classes support inheritance")
            );
        }
        self.skip_newlines();
        let open = self.expect(&TokenKind::LBrace, "to open the struct body")?;
        let mut fields = Vec::new();
        loop {
            self.skip_newlines();
            match self.kind() {
                TokenKind::RBrace => {
                    self.bump();
                    break;
                }
                TokenKind::Eof => return Err(self.unclosed(&open)),
                TokenKind::Semicolon => {
                    return Err(self.error_here(
                        "`;` is not allowed in a struct definition; put each member on its own line",
                    ));
                }
                _ => {}
            }
            let field_start = self.start();
            let Some(ty) = self.type_spec()? else {
                return Err(self.error_here(format!(
                    "expected a member type such as `real scalar`, found {}",
                    self.kind()
                )));
            };
            let names = self.name_list("a member name")?;
            fields.push(FieldDecl {
                ty,
                names,
                span: self.span_from(field_start),
            });
            self.member_terminator("struct")?;
        }
        Ok(StructDef {
            name,
            fields,
            span: self.span_from(start),
        })
    }

    fn class_def(&mut self) -> PResult<ClassDef> {
        let start = self.start();
        self.bump();
        let name = self.expect_ident("a class name")?;
        let extends = if self.at_contextual("extends") {
            self.bump();
            Some(self.expect_ident("a parent class name")?)
        } else {
            None
        };
        self.skip_newlines();
        let open = self.expect(&TokenKind::LBrace, "to open the class body")?;
        let mut members = Vec::new();
        let mut access = None;
        loop {
            self.skip_newlines();
            match self.kind() {
                TokenKind::RBrace => {
                    self.bump();
                    break;
                }
                TokenKind::Eof => return Err(self.unclosed(&open)),
                TokenKind::Semicolon => {
                    return Err(self.error_here(
                        "`;` is not allowed in a class definition; put each member on its own line",
                    ));
                }
                _ => {}
            }
            if *self.nth_kind(1) == TokenKind::Colon {
                let label = match self.kind() {
                    TokenKind::Keyword(Keyword::Public) => Some(Access::Public),
                    TokenKind::Keyword(Keyword::Protected) => Some(Access::Protected),
                    TokenKind::Keyword(Keyword::Private) => Some(Access::Private),
                    _ => None,
                };
                if let Some(label) = label {
                    self.bump();
                    self.bump();
                    access = Some(label);
                    continue;
                }
            }
            let member_start = self.start();
            let mut modifiers = Vec::new();
            loop {
                let modifier = match self.kind() {
                    TokenKind::Keyword(Keyword::Public) => MemberModifier::Public,
                    TokenKind::Keyword(Keyword::Protected) => MemberModifier::Protected,
                    TokenKind::Keyword(Keyword::Private) => MemberModifier::Private,
                    TokenKind::Keyword(Keyword::Static) => MemberModifier::Static,
                    TokenKind::Keyword(Keyword::Virtual) => MemberModifier::Virtual,
                    TokenKind::Ident(word) if word == "final" => MemberModifier::Final,
                    _ => break,
                };
                self.bump();
                modifiers.push(modifier);
            }
            let ty = match self.type_spec()? {
                Some(ty) => {
                    // Black-box Stata 19.5: class member modifiers (`final`, `virtual`, `static`,
                    // `public`, `protected`, `private`) may also follow the return/field type
                    // (e.g. `real scalar final f()`, `void virtual f()`), while bare
                    // `real scalar final` or `real scalar final, b` remains r(3000).
                    loop {
                        let modifier = match self.kind() {
                            TokenKind::Keyword(Keyword::Public) => MemberModifier::Public,
                            TokenKind::Keyword(Keyword::Protected) => MemberModifier::Protected,
                            TokenKind::Keyword(Keyword::Private) => MemberModifier::Private,
                            TokenKind::Keyword(Keyword::Static) => MemberModifier::Static,
                            TokenKind::Keyword(Keyword::Virtual) => MemberModifier::Virtual,
                            TokenKind::Ident(word)
                                if word == "final"
                                    && !modifiers.contains(&MemberModifier::Final)
                                    && matches!(self.nth_kind(1), TokenKind::Ident(_)) =>
                            {
                                MemberModifier::Final
                            }
                            _ => break,
                        };
                        self.bump();
                        modifiers.push(modifier);
                    }
                    ty
                }
                // Black-box Stata 19.5: untyped class member/method declarations default to
                // `transmorphic matrix` (even under `mata set matastrict on`).
                None if matches!(self.kind(), TokenKind::Ident(_)) => TypeSpec {
                    eltype: Some(ElType::Transmorphic),
                    orgtype: Some(OrgType::Matrix),
                    span: Span::point(self.start()),
                },
                None => {
                    return Err(self.error_here(format!(
                        "expected a member type such as `real scalar`, found {}",
                        self.kind()
                    )));
                }
            };
            let mut declarators = Vec::new();
            loop {
                let declarator_start = self.start();
                let name = self.expect_ident("a member name")?;
                if matches!(name.name.as_str(), "this" | "super")
                    || (name.name == "final"
                        && declarators.is_empty()
                        && !modifiers.contains(&MemberModifier::Final))
                {
                    return Err(ParseError {
                        message: format!("unexpected `{}` as a class member name", name.name),
                        span: self.span_from(declarator_start),
                    });
                }
                let params = if self.at(&TokenKind::LParen) {
                    Some(self.params()?)
                } else {
                    None
                };
                declarators.push(MemberDeclarator {
                    name,
                    params,
                    span: self.span_from(declarator_start),
                });
                if !self.eat(&TokenKind::Comma) {
                    break;
                }
                self.skip_newlines();
            }
            members.push(ClassMember {
                access,
                modifiers,
                ty,
                declarators,
                span: self.span_from(member_start),
            });
            self.member_terminator("class")?;
        }
        Ok(ClassDef {
            name,
            extends,
            members,
            span: self.span_from(start),
        })
    }

    /// Struct and class members end at a newline only.
    fn member_terminator(&mut self, what: &str) -> PResult<()> {
        match self.kind() {
            TokenKind::Newline => {
                self.bump();
                Ok(())
            }
            TokenKind::Semicolon => Err(self.error_here(format!(
                "`;` is not allowed in a {what} definition; put each member on its own line"
            ))),
            TokenKind::RBrace => Err(self.error_here(format!(
                "a {what} member declaration must end with a new line before `}}`"
            ))),
            other => Err(self.error_here(format!(
                "expected a new line after the {what} member declaration, found {other}"
            ))),
        }
    }

    /// `name {, name}`, allowing a line break after each comma.
    fn name_list(&mut self, what: &str) -> PResult<Vec<Ident>> {
        let mut names = vec![self.expect_ident(what)?];
        while self.eat(&TokenKind::Comma) {
            self.skip_newlines();
            names.push(self.expect_ident(what)?);
        }
        Ok(names)
    }

    fn unclosed(&self, open: &Token) -> ParseError {
        ParseError::new(
            format!(
                "`{}` opened at line {}, column {} is never closed",
                open.kind.punct().unwrap_or("?"),
                open.span.start.line,
                open.span.start.column
            ),
            open.span,
        )
    }

    // ---------------------------------------------------------------------------------------
    // Statements
    // ---------------------------------------------------------------------------------------

    fn block(&mut self) -> PResult<Block> {
        let open = self.expect(&TokenKind::LBrace, "to open a block")?;
        self.block_depth += 1;
        let result = self.block_body(&open);
        self.block_depth -= 1;
        let stmts = result?;
        Ok(Block {
            stmts,
            span: self.span_from(open.span.start),
        })
    }

    fn block_body(&mut self, open: &Token) -> PResult<Vec<Stmt>> {
        let mut stmts = Vec::new();
        loop {
            self.skip_separators();
            match self.kind() {
                TokenKind::RBrace => {
                    self.bump();
                    return Ok(stmts);
                }
                TokenKind::Eof => return Err(self.unclosed(open)),
                _ => {}
            }
            let before = self.pos;
            match self.stmt() {
                Ok(stmt) => stmts.push(stmt),
                Err(err) if self.recover => {
                    self.errors.push(err);
                    self.synchronize(before);
                }
                Err(err) => return Err(err),
            }
        }
    }

    /// The body of `if`/`for`/`while`/`do` or a one-statement function: may start on the
    /// next line, and may be a lone `;`.
    fn body_stmt(&mut self, what: &str) -> PResult<Stmt> {
        self.skip_newlines();
        if matches!(self.kind(), TokenKind::Eof | TokenKind::RBrace) {
            return Err(self.error_here(format!("expected {what}, found {}", self.kind())));
        }
        self.stmt()
    }

    /// A statement must end at `;`, a newline, or the end of input (not at `}`).
    fn terminator(&mut self) -> PResult<()> {
        match self.kind() {
            TokenKind::Semicolon | TokenKind::Newline => {
                self.bump();
                Ok(())
            }
            TokenKind::Eof => Ok(()),
            TokenKind::RBrace => Err(self.error_here(
                "expected `;` or a new line before `}` (Mata does not end a statement at `}`)",
            )),
            other => Err(self.error_here(format!(
                "expected `;` or end of line after the statement, found {other}"
            ))),
        }
    }

    fn require_function(&self, what: &str) -> PResult<()> {
        if self.in_function {
            Ok(())
        } else {
            Err(self.error_here(format!("{what} is only allowed inside a function body")))
        }
    }

    fn stmt(&mut self) -> PResult<Stmt> {
        if self.nesting >= MAX_NESTING {
            return Err(self.too_deep());
        }
        self.nesting += 1;
        let result = self.stmt_inner();
        self.nesting -= 1;
        result
    }

    /// Dispatch on the first token. Compound statements go straight to their own functions so
    /// the statement-recursion path does not carry [`Self::simple_stmt`]'s large frame.
    fn stmt_inner(&mut self) -> PResult<Stmt> {
        let start = self.start();
        match self.kind() {
            TokenKind::Keyword(Keyword::If) => self.if_stmt(start),
            TokenKind::Keyword(Keyword::For) => self.for_stmt(start),
            TokenKind::Keyword(Keyword::While) => self.while_stmt(start),
            TokenKind::Keyword(Keyword::Do) => self.do_stmt(start),
            TokenKind::LBrace => self.block_stmt(start),
            _ => self.simple_stmt(start),
        }
    }

    fn block_stmt(&mut self, start: Position) -> PResult<Stmt> {
        let block = self.block()?;
        Ok(Stmt {
            kind: StmtKind::Block(block),
            span: self.span_from(start),
        })
    }

    /// Statements that do not contain other statements.
    fn simple_stmt(&mut self, start: Position) -> PResult<Stmt> {
        let kind = match self.kind().clone() {
            TokenKind::Semicolon => {
                self.bump();
                StmtKind::Empty
            }
            TokenKind::Keyword(keyword) => match keyword {
                Keyword::Break | Keyword::Continue => {
                    if self.loop_depth == 0 {
                        return Err(self.error_here(format!(
                            "`{}` is only allowed inside a loop",
                            keyword.as_str()
                        )));
                    }
                    self.bump();
                    if keyword == Keyword::Break {
                        StmtKind::Break
                    } else {
                        StmtKind::Continue
                    }
                }
                Keyword::Return => {
                    self.require_function("`return`")?;
                    self.bump();
                    let value = if self.at(&TokenKind::LParen) {
                        let open = self.bump();
                        let value = self.with_no_comma(false, |p| p.expr(0))?;
                        self.expect_close(&TokenKind::RParen, &open)?;
                        Some(value)
                    } else {
                        None
                    };
                    if value.is_none()
                        && !matches!(
                            self.kind(),
                            TokenKind::Newline
                                | TokenKind::Semicolon
                                | TokenKind::Eof
                                | TokenKind::RBrace
                        )
                    {
                        return Err(self.error_here(
                            "a returned value must be parenthesized: `return(value)`",
                        ));
                    }
                    StmtKind::Return(value)
                }
                Keyword::Goto => {
                    self.require_function("`goto`")?;
                    self.bump();
                    StmtKind::Goto(self.expect_ident("a label name after `goto`")?)
                }
                Keyword::Pragma => {
                    self.require_function("`pragma`")?;
                    self.bump();
                    let kind = match self.kind() {
                        TokenKind::Ident(word) if word == "unused" => PragmaKind::Unused,
                        TokenKind::Ident(word) if word == "unset" => PragmaKind::Unset,
                        other => {
                            return Err(self.error_here(format!(
                                "expected `unused` or `unset` after `pragma`, found {other}"
                            )));
                        }
                    };
                    self.bump();
                    let name = self.expect_ident("a variable name")?;
                    StmtKind::Pragma { kind, name }
                }
                Keyword::Version => {
                    self.bump();
                    let number = if let TokenKind::Real(lit) = self.kind() {
                        let lit = lit.clone();
                        self.bump();
                        Some(lit)
                    } else {
                        None
                    };
                    StmtKind::Version(number)
                }
                Keyword::External => StmtKind::Decl(self.var_decl()?),
                Keyword::Struct | Keyword::Class if self.at_aggregate_definition() => {
                    return Err(self.error_here(format!(
                        "`{}` definitions are only allowed at the top level",
                        keyword.as_str()
                    )));
                }
                keyword if keyword.starts_type() => StmtKind::Decl(self.var_decl()?),
                Keyword::Function => {
                    return Err(
                        self.error_here("function definitions are only allowed at the top level")
                    );
                }
                Keyword::Static
                | Keyword::Public
                | Keyword::Private
                | Keyword::Protected
                | Keyword::Virtual => {
                    return Err(self.error_here(format!(
                        "`{}` is only valid on class members",
                        keyword.as_str()
                    )));
                }
                Keyword::Mata => {
                    return Err(self.error_here(
                        "`mata` commands are only allowed at the top level of a Mata block",
                    ));
                }
                Keyword::Else => {
                    return Err(self.error_here("`else` without a matching `if`"));
                }
                Keyword::End => {
                    return Err(self.error_here(
                        "unexpected `end`: pass only the contents of a `mata` block to the parser",
                    ));
                }
                _ => StmtKind::Expr(self.expr(0)?),
            },
            TokenKind::Ident(name) if *self.nth_kind(1) == TokenKind::Colon => {
                self.require_function("a statement label")?;
                let token = self.bump();
                self.bump();
                // A label needs no terminator: `again:` may share its line with a statement.
                return Ok(Stmt {
                    kind: StmtKind::Label(Ident::new(name, token.span)),
                    span: self.span_from(start),
                });
            }
            _ => StmtKind::Expr(self.expr(0)?),
        };
        let span = self.span_from(start);
        if !matches!(kind, StmtKind::Empty) {
            self.terminator()?;
        }
        Ok(Stmt { kind, span })
    }

    fn var_decl(&mut self) -> PResult<VarDecl> {
        let start = self.start();
        if !self.in_function {
            return Err(
                self.error_here("variable declarations are only allowed inside function bodies")
            );
        }
        let external = self.eat_keyword(Keyword::External);
        if self.at_keyword(Keyword::Static) {
            return Err(self.error_here("Mata has no `static` local variables"));
        }
        let ty = self.type_spec()?;
        if ty.is_none() && !external {
            return Err(self.error_here(format!("expected a type, found {}", self.kind())));
        }
        let mut names = Vec::new();
        loop {
            names.push(self.expect_ident("a variable name")?);
            if self.at(&TokenKind::LParen) {
                return Err(self
                    .error_here("functions cannot be declared or defined inside a function body"));
            }
            if !self.eat(&TokenKind::Comma) {
                break;
            }
            self.skip_newlines();
        }
        Ok(VarDecl {
            external,
            ty,
            names,
            span: self.span_from(start),
        })
    }

    /// `( expr )` after `if`, `while`, and `do ... while`.
    fn paren_condition(&mut self, keyword: &str) -> PResult<Expr> {
        let open = self.expect(&TokenKind::LParen, &format!("after `{keyword}`"))?;
        let cond = self.with_no_comma(false, |p| p.expr(0))?;
        self.expect_close(&TokenKind::RParen, &open)?;
        Ok(cond)
    }

    /// `if (c) s [else s]`. An `else if` chain is read iteratively (and folded into nested
    /// [`StmtKind::If`]s afterwards), so long dispatch chains do not deepen the recursion.
    fn if_stmt(&mut self, start: Position) -> PResult<Stmt> {
        let mut arms: Vec<(Position, Expr, Stmt)> = Vec::new();
        let mut arm_start = start;
        let else_branch = loop {
            self.bump();
            let cond = self.paren_condition("if")?;
            let then_branch = self.body_stmt("a statement after `if (...)`")?;
            arms.push((arm_start, cond, then_branch));
            // `else` may start the next line, but not continue the current one (the
            // then-branch's terminator has already been consumed).
            let mut lookahead = self.pos;
            while self.tokens[lookahead].kind == TokenKind::Newline {
                lookahead += 1;
            }
            if self.tokens[lookahead].kind != TokenKind::Keyword(Keyword::Else) {
                break None;
            }
            self.pos = lookahead + 1;
            self.skip_newlines();
            if self.at_keyword(Keyword::If) {
                arm_start = self.start();
                continue;
            }
            break Some(self.body_stmt("a statement after `else`")?);
        };
        let end = self.prev_end();
        let mut tail = else_branch.map(Box::new);
        while let Some((arm_start, cond, then_branch)) = arms.pop() {
            tail = Some(Box::new(Stmt {
                kind: StmtKind::If {
                    cond,
                    then_branch: Box::new(then_branch),
                    else_branch: tail,
                },
                span: Span::new(arm_start, end),
            }));
        }
        Ok(*tail.expect("an `if` statement has at least one arm"))
    }

    fn for_stmt(&mut self, start: Position) -> PResult<Stmt> {
        self.bump();
        let open = self.expect(&TokenKind::LParen, "after `for`")?;
        let (init, cond, step) = self.with_no_comma(false, |p| {
            let init = if p.at(&TokenKind::Semicolon) {
                None
            } else {
                Some(Box::new(p.expr(0)?))
            };
            p.expect(&TokenKind::Semicolon, "after the `for` initializer")?;
            let cond = if p.at(&TokenKind::Semicolon) {
                if !p.options.empty_for_condition {
                    return Err(p.error_here("a `for` loop requires a condition"));
                }
                None
            } else {
                Some(Box::new(p.expr(0)?))
            };
            p.expect(&TokenKind::Semicolon, "after the `for` condition")?;
            let step = if p.at(&TokenKind::RParen) {
                None
            } else {
                Some(Box::new(p.expr(0)?))
            };
            Ok((init, cond, step))
        })?;
        self.expect_close(&TokenKind::RParen, &open)?;
        let body = Box::new(self.in_loop(|p| p.body_stmt("a loop body after `for (...)`"))?);
        Ok(Stmt {
            kind: StmtKind::For {
                init,
                cond,
                step,
                body,
            },
            span: self.span_from(start),
        })
    }

    fn while_stmt(&mut self, start: Position) -> PResult<Stmt> {
        self.bump();
        let cond = self.paren_condition("while")?;
        let body = Box::new(self.in_loop(|p| p.body_stmt("a loop body after `while (...)`"))?);
        Ok(Stmt {
            kind: StmtKind::While { cond, body },
            span: self.span_from(start),
        })
    }

    fn do_stmt(&mut self, start: Position) -> PResult<Stmt> {
        self.bump();
        let body = Box::new(self.in_loop(|p| p.body_stmt("a loop body after `do`"))?);
        self.skip_newlines();
        if !self.eat_keyword(Keyword::While) {
            return Err(self.error_here(format!(
                "expected `while (...)` to end the `do` loop, found {}",
                self.kind()
            )));
        }
        let cond = self.paren_condition("while")?;
        let span = self.span_from(start);
        self.terminator()?;
        Ok(Stmt {
            kind: StmtKind::DoWhile { body, cond },
            span,
        })
    }

    // ---------------------------------------------------------------------------------------
    // Expressions
    // ---------------------------------------------------------------------------------------

    fn expr(&mut self, min_bp: u8) -> PResult<Expr> {
        if self.nesting >= MAX_NESTING {
            return Err(self.too_deep());
        }
        self.nesting += 1;
        let result = self.expr_inner(min_bp);
        self.nesting -= 1;
        result
    }

    fn expr_inner(&mut self, min_bp: u8) -> PResult<Expr> {
        self.skip_newlines();
        let (mut lhs, mut parenthesized) = self.prefix()?;
        loop {
            match self.infix(lhs, parenthesized, min_bp)? {
                Step::More(next) => {
                    lhs = next;
                    parenthesized = false;
                }
                Step::Done(done) => return Ok(done),
            }
        }
    }

    /// One postfix or infix step on `lhs`, or [`Step::Done`] when the next token does not
    /// continue the expression at this binding power. Every arm delegates to its own function,
    /// keeping this frame, which sits on the stack at every nesting level, small.
    fn infix(&mut self, lhs: Expr, parenthesized: bool, min_bp: u8) -> PResult<Step> {
        // `X'X` and `X'(...)`: a name or `(` right after a transpose multiplies.
        if matches!(self.kind(), TokenKind::Ident(_) | TokenKind::LParen)
            && self.pos > 0
            && self.tokens[self.pos - 1].kind == TokenKind::Quote
        {
            return self.implicit_mul(lhs, min_bp);
        }
        match self.kind() {
            TokenKind::LBracket => self.index(lhs).map(Step::More),
            TokenKind::LSubmatrix => self.submatrix(lhs).map(Step::More),
            TokenKind::LParen
                if parenthesized
                    || matches!(lhs.kind, ExprKind::Ident(_) | ExprKind::Member { .. }) =>
            {
                self.call(lhs).map(Step::More)
            }
            TokenKind::Dot => self.member(lhs, false),
            // `s.   field`: whitespace after the member dot lexes the dot as a missing value.
            TokenKind::Missing(crate::ast::MissingTag::Dot)
                if matches!(self.nth_kind(1), TokenKind::Ident(_)) =>
            {
                self.member(lhs, false)
            }
            TokenKind::Arrow => self.member(lhs, true),
            TokenKind::PlusPlus => self.postfix_incdec(lhs, parenthesized, IncDecOp::PostIncrement),
            TokenKind::MinusMinus => {
                self.postfix_incdec(lhs, parenthesized, IncDecOp::PostDecrement)
            }
            TokenKind::Quote => self.transpose(lhs, min_bp),
            TokenKind::Question if TERNARY_BINDING_POWER >= min_bp => {
                self.ternary(lhs).map(Step::More)
            }
            kind => {
                if let Some(op) = assign_op(kind) {
                    if ASSIGN_BINDING_POWER < min_bp {
                        return Ok(Step::Done(lhs));
                    }
                    self.assignment(lhs, op).map(Step::More)
                } else if let Some(op) = binary_op(kind, self.no_comma) {
                    self.binary_step(lhs, op, min_bp)
                } else {
                    Ok(Step::Done(lhs))
                }
            }
        }
    }

    fn implicit_mul(&mut self, lhs: Expr, min_bp: u8) -> PResult<Step> {
        let bp = BinaryOp::Mul.binding_power();
        if bp < min_bp {
            return Ok(Step::Done(lhs));
        }
        let rhs = self.expr(bp + 1)?;
        Ok(Step::More(binary(BinaryOp::Mul, lhs, rhs)))
    }

    fn binary_step(&mut self, lhs: Expr, op: BinaryOp, min_bp: u8) -> PResult<Step> {
        let bp = op.binding_power();
        if bp < min_bp {
            return Ok(Step::Done(lhs));
        }
        self.bump();
        let rhs = if matches!(op, BinaryOp::Pow | BinaryOp::ColonPow) {
            self.power_operand(bp)?
        } else {
            self.expr(bp + 1)?
        };
        Ok(Step::More(binary(op, lhs, rhs)))
    }

    fn member(&mut self, lhs: Expr, arrow: bool) -> PResult<Step> {
        self.bump();
        let field = self.expect_ident("a member name")?;
        let span = lhs.span.to(field.span);
        Ok(Step::More(Expr::new(
            ExprKind::Member {
                base: Box::new(lhs),
                field,
                arrow,
            },
            span,
        )))
    }

    fn postfix_incdec(&mut self, lhs: Expr, parenthesized: bool, op: IncDecOp) -> PResult<Step> {
        // A bare variable, or a struct member (`s.i--`, `p->n++`, `(s.n)++`); probes show
        // `(i)++` and `X[1,1]++` are syntax errors.
        let ok = match &lhs.kind {
            ExprKind::Ident(_) => !parenthesized,
            ExprKind::Member { .. } => true,
            _ => false,
        };
        if !ok {
            return Err(self.error_here(format!(
                "postfix `{}` can only follow a variable name",
                op.symbol()
            )));
        }
        let token = self.bump();
        let span = lhs.span;
        let target = self.to_lvalue(lhs)?;
        let target = Lvalue {
            kind: target.kind,
            span,
            parenthesized: target.parenthesized,
        };
        Ok(Step::More(Expr::new(
            ExprKind::IncDec {
                op,
                target: Box::new(target),
            },
            span.to(token.span),
        )))
    }

    fn transpose(&mut self, lhs: Expr, min_bp: u8) -> PResult<Step> {
        if TRANSPOSE_BINDING_POWER < min_bp {
            return Ok(Step::Done(lhs));
        }
        let token = self.bump();
        let span = lhs.span.to(token.span);
        Ok(Step::More(unary(UnaryOp::Transpose, lhs, span)))
    }

    /// The right operand of `^` / `:^`: a leading `-` negates only the next operand, so
    /// `2^-1^2` is `(2^-1)^2`.
    fn power_operand(&mut self, bp: u8) -> PResult<Expr> {
        let mut negations = Vec::new();
        loop {
            self.skip_newlines();
            if !self.at(&TokenKind::Minus) {
                break;
            }
            let depth = self.nesting as usize + negations.len();
            if depth >= MAX_NESTING as usize {
                return Err(self.too_deep());
            }
            negations.push(self.bump().span);
        }
        let mut operand = self.expr(bp + 1)?;
        while let Some(minus) = negations.pop() {
            let span = minus.to(operand.span);
            operand = unary(UnaryOp::Neg, operand, span);
        }
        Ok(operand)
    }

    /// Prefix operators and primaries. The flag reports a parenthesized expression, which
    /// may be called (`(*fp)(x)`).
    fn prefix(&mut self) -> PResult<(Expr, bool)> {
        let expr = match self.kind() {
            TokenKind::LParen => return self.paren(),
            TokenKind::Minus => self.prefix_op(UnaryOp::Neg, NEG_BINDING_POWER),
            TokenKind::Plus if self.options.unary_plus => {
                self.prefix_op(UnaryOp::Plus, NEG_BINDING_POWER)
            }
            TokenKind::Bang => self.prefix_op(UnaryOp::Not, NOT_BINDING_POWER),
            TokenKind::Star => self.prefix_op(UnaryOp::Deref, PREFIX_BINDING_POWER),
            TokenKind::Amp => self.addr_of(),
            TokenKind::PlusPlus => self.pre_incdec(IncDecOp::PreIncrement),
            TokenKind::MinusMinus => self.pre_incdec(IncDecOp::PreDecrement),
            _ => self.primary(),
        };
        Ok((expr?, false))
    }

    /// Literals and names.
    fn primary(&mut self) -> PResult<Expr> {
        let kind = match self.kind().clone() {
            TokenKind::Real(lit) => ExprKind::Real(lit),
            TokenKind::Imaginary(lit) => ExprKind::Imaginary(lit),
            TokenKind::Missing(tag) => ExprKind::Missing(tag),
            TokenKind::Str { value, style } => ExprKind::String { value, style },
            TokenKind::Keyword(Keyword::Null) => ExprKind::Null,
            TokenKind::Ident(name) => ExprKind::Ident(name),
            TokenKind::ColonColon => {
                // `::f()`: the global function `f`, bypassing a class method of that name.
                let start = self.start();
                self.bump();
                let name = self.expect_ident("a function name after `::`")?;
                return Ok(Expr::new(
                    ExprKind::Ident(format!("::{}", name.name)),
                    self.span_from(start),
                ));
            }
            TokenKind::Plus => {
                return Err(self.error_here("unary `+` is not valid Mata syntax"));
            }
            TokenKind::Eof => {
                return Err(self.error_here("unexpected end of input; expected an expression"));
            }
            TokenKind::Newline => {
                return Err(self.error_here("unexpected end of line; expected an expression"));
            }
            other => {
                return Err(self.error_here(format!("expected an expression, found {other}")));
            }
        };
        let token = self.bump();
        Ok(Expr::new(kind, token.span))
    }

    /// `( expr )`; the span covers the parentheses.
    fn paren(&mut self) -> PResult<(Expr, bool)> {
        if *self.nth_kind(1) == TokenKind::Keyword(Keyword::Void)
            && *self.nth_kind(2) == TokenKind::RParen
        {
            // `(void) expr`: evaluate and discard.
            let open = self.bump();
            self.bump();
            self.bump();
            let operand = self.expr(PREFIX_BINDING_POWER)?;
            let span = open.span.to(operand.span);
            return Ok((unary(UnaryOp::Void, operand, span), false));
        }
        let open = self.bump();
        if self.at(&TokenKind::RParen) {
            return Err(ParseError::new(
                "`()` is not a valid expression; use J(0, 0, .) for an empty matrix",
                open.span.to(self.peek().span),
            ));
        }
        let saved = std::mem::replace(&mut self.no_comma, false);
        let inner = self.expr(0);
        self.no_comma = saved;
        let mut inner = inner?;
        self.expect_close(&TokenKind::RParen, &open)?;
        inner.span = self.span_from(open.span.start);
        inner.parenthesized = true;
        Ok((inner, true))
    }

    /// `&x`, or `&f()`, which is a pointer to function `f` rather than a call.
    fn addr_of(&mut self) -> PResult<Expr> {
        if let (TokenKind::Ident(name), TokenKind::LParen, TokenKind::RParen) =
            (self.nth_kind(1), self.nth_kind(2), self.nth_kind(3))
        {
            let name = name.clone();
            let start = self.start();
            self.bump();
            let name_token = self.bump();
            self.bump();
            self.bump();
            return Ok(Expr::new(
                ExprKind::FuncAddr(Ident::new(name, name_token.span)),
                self.span_from(start),
            ));
        }
        self.prefix_op(UnaryOp::AddrOf, PREFIX_BINDING_POWER)
    }

    fn pre_incdec(&mut self, op: IncDecOp) -> PResult<Expr> {
        let token = self.bump();
        let operand = self.expr(PREFIX_BINDING_POWER)?;
        let target = self.to_lvalue(operand)?;
        let span = token.span.to(target.span);
        Ok(Expr::new(
            ExprKind::IncDec {
                op,
                target: Box::new(target),
            },
            span,
        ))
    }

    fn prefix_op(&mut self, op: UnaryOp, bp: u8) -> PResult<Expr> {
        let token = self.bump();
        let operand = self.expr(bp)?;
        let span = token.span.to(operand.span);
        Ok(unary(op, operand, span))
    }

    fn ternary(&mut self, cond: Expr) -> PResult<Expr> {
        self.bump();
        // The then-branch holds anything that binds tighter than `?:` (joins included),
        // but not a bare nested conditional or assignment.
        let then_expr = self.expr(ROWJOIN_BINDING_POWER)?;
        if !self.at(&TokenKind::Colon) {
            let hint = match &then_expr.kind {
                // `c ? 1 :-1` lexes `:-` as one token, so the then-branch swallowed it.
                ExprKind::Binary { op, .. } if op.is_colon() => format!(
                    " (`{}` here is the elementwise operator, not `:` followed by `{}`; add a \
                     space after the `:`)",
                    op.symbol(),
                    &op.symbol()[1..]
                ),
                _ if self.at(&TokenKind::Question) => {
                    " (parenthesize a conditional nested in the then-branch)".to_string()
                }
                _ => String::new(),
            };
            return Err(self.error_here(format!(
                "expected `:` in conditional expression, found {}{hint}",
                self.kind()
            )));
        }
        self.bump();
        let else_expr = self.expr(TERNARY_BINDING_POWER)?;
        let span = cond.span.to(else_expr.span);
        Ok(Expr::new(
            ExprKind::Ternary {
                cond: Box::new(cond),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(else_expr),
            },
            span,
        ))
    }

    fn assignment(&mut self, lhs: Expr, op: AssignOp) -> PResult<Expr> {
        if op != AssignOp::Assign && !self.options.compound_assignment {
            return Err(self.error_here(format!(
                "compound assignment `{}` is not Mata syntax; write `x = x {} y`",
                op.symbol(),
                op.binary_op().map_or("?", BinaryOp::symbol)
            )));
        }
        let target = self.to_lvalue(lhs)?;
        self.bump();
        let value = self.expr(ASSIGN_BINDING_POWER)?;
        let span = target.span.to(value.span);
        Ok(Expr::new(
            ExprKind::Assign {
                op,
                target: Box::new(target),
                value: Box::new(value),
            },
            span,
        ))
    }

    fn to_lvalue(&self, expr: Expr) -> PResult<Lvalue> {
        let span = expr.span;
        let parenthesized = expr.parenthesized;
        let kind = match expr.kind {
            ExprKind::Ident(name) => LvalueKind::Var(name),
            ExprKind::Index { base, subscript } => LvalueKind::Index {
                base: Box::new(self.to_lvalue_base(*base)?),
                subscript,
            },
            ExprKind::Submatrix { base, range } => LvalueKind::Submatrix {
                base: Box::new(self.to_lvalue_base(*base)?),
                range,
            },
            ExprKind::Member {
                base,
                field,
                arrow: true,
            } => LvalueKind::Arrow {
                pointer: base,
                field,
            },
            ExprKind::Member {
                base,
                field,
                arrow: false,
            } => LvalueKind::Field {
                base: Box::new(self.to_lvalue_base(*base)?),
                field,
            },
            ExprKind::Unary {
                op: UnaryOp::Deref,
                operand,
            } => LvalueKind::Deref(operand),
            _ => {
                return Err(ParseError::new(
                    "invalid assignment target: expected a variable, subscript, member, or `*pointer`",
                    span,
                ));
            }
        };
        Ok(Lvalue {
            kind,
            span,
            parenthesized,
        })
    }

    /// The base of a member or subscript target: any target, or a parenthesized assignment
    /// (`(s = smatrix()).M = X`, boottest's idiom).
    fn to_lvalue_base(&self, expr: Expr) -> PResult<Lvalue> {
        if matches!(
            expr.kind,
            ExprKind::Assign {
                op: AssignOp::Assign,
                ..
            }
        ) {
            let span = expr.span;
            let parenthesized = expr.parenthesized;
            return Ok(Lvalue {
                kind: LvalueKind::Expr(Box::new(expr)),
                span,
                parenthesized,
            });
        }
        self.to_lvalue(expr)
    }

    fn call(&mut self, mut callee: Expr) -> PResult<Expr> {
        if self.options.old_date
            && let ExprKind::Ident(name) = &mut callee.kind
            && name == "date"
        {
            *name = "date below version 10".to_string();
        }
        let open = self.bump();
        let args = self.with_no_comma(true, |p| {
            let mut args = Vec::new();
            if p.at(&TokenKind::RParen) {
                return Ok(args);
            }
            loop {
                args.push(p.expr(0)?);
                // Mata permits a single trailing comma in any non-empty call argument list
                // (`f(a,)`, `f(a, b,)`), passing the arguments before it; `f(,)` and `f(a,,)`
                // remain syntax errors.
                if !p.eat(&TokenKind::Comma) || p.at(&TokenKind::RParen) {
                    return Ok(args);
                }
            }
        })?;
        let close = self.expect_close(&TokenKind::RParen, &open)?;
        let span = callee.span.to(close.span);
        Ok(Expr::new(
            ExprKind::Call {
                callee: Box::new(callee),
                args,
            },
            span,
        ))
    }

    fn index(&mut self, base: Expr) -> PResult<Expr> {
        let open = self.bump();
        let subscript = self.with_no_comma(true, |p| {
            if p.at(&TokenKind::RBracket) {
                return Err(p.error_here("empty subscript `[]`"));
            }
            // An omitted row or column index (`X[i,]`, `X[,j]`, `X[,]`) selects every row or
            // column, exactly like `.`.
            let first = if p.at(&TokenKind::Comma) {
                p.omitted_index()
            } else {
                p.expr(0)?
            };
            if !p.eat(&TokenKind::Comma) {
                return Ok(Subscript::Single(Box::new(first)));
            }
            let second = if p.at(&TokenKind::RBracket) {
                p.omitted_index()
            } else {
                p.expr(0)?
            };
            if p.at(&TokenKind::Comma) {
                return Err(p.error_here("a subscript takes at most two indices: `[row, col]`"));
            }
            Ok(Subscript::Pair(Box::new(first), Box::new(second)))
        })?;
        let close = self.expect_close(&TokenKind::RBracket, &open)?;
        let span = base.span.to(close.span);
        Ok(Expr::new(
            ExprKind::Index {
                base: Box::new(base),
                subscript,
            },
            span,
        ))
    }

    /// The `.` an omitted subscript index stands for (an empty span at the current token).
    fn omitted_index(&self) -> Expr {
        Expr::new(
            ExprKind::Missing(crate::ast::MissingTag::Dot),
            Span::point(self.start()),
        )
    }

    fn submatrix(&mut self, base: Expr) -> PResult<Expr> {
        let open = self.bump();
        let range = self.with_no_comma(false, |p| p.expr(0))?;
        let close = self.expect_close(&TokenKind::RSubmatrix, &open)?;
        let span = base.span.to(close.span);
        Ok(Expr::new(
            ExprKind::Submatrix {
                base: Box::new(base),
                range: Box::new(range),
            },
            span,
        ))
    }
}

/// Outcome of one [`Parser::infix`] step.
enum Step {
    /// The expression grew; keep going.
    More(Expr),
    /// The next token does not continue this expression.
    Done(Expr),
}

fn unary(op: UnaryOp, operand: Expr, span: Span) -> Expr {
    Expr::new(
        ExprKind::Unary {
            op,
            operand: Box::new(operand),
        },
        span,
    )
}

fn binary(op: BinaryOp, lhs: Expr, rhs: Expr) -> Expr {
    let span = lhs.span.to(rhs.span);
    Expr::new(
        ExprKind::Binary {
            op,
            lhs: Box::new(lhs),
            rhs: Box::new(rhs),
        },
        span,
    )
}
