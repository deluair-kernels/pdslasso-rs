//! Zero-dependency CSV table parser for numeric & categorical econometric datasets.

use crate::error::{PdslassoError, Result};
use std::collections::BTreeMap;

/// Parsed tabular dataset stored by column name.
#[derive(Debug, Clone)]
pub struct CsvTable {
    /// Column headers in order.
    pub headers: Vec<String>,
    /// Number of data rows.
    pub nrows: usize,
    /// Raw string values per column.
    pub raw_columns: BTreeMap<String, Vec<String>>,
}

impl CsvTable {
    /// Parses CSV text with a header row (supports quoted fields and `\r\n` / `\n`).
    pub fn parse(input: &str) -> Result<Self> {
        let mut lines = split_csv_lines(input);
        if lines.is_empty() {
            return Err(PdslassoError::ParseError("empty CSV input".to_string()));
        }
        let header_line = lines.remove(0);
        let headers = parse_csv_row(&header_line)?;
        if headers.is_empty() {
            return Err(PdslassoError::ParseError(
                "CSV header row is empty".to_string(),
            ));
        }
        let ncols = headers.len();
        let mut cols: Vec<Vec<String>> = vec![Vec::with_capacity(lines.len()); ncols];
        let mut nrows = 0usize;
        for (line_idx, line) in lines.iter().enumerate() {
            if line.trim().is_empty() {
                continue;
            }
            let cells = parse_csv_row(line)?;
            if cells.len() != ncols {
                return Err(PdslassoError::DimensionMismatch {
                    expected: ncols,
                    got: cells.len(),
                    context: format!("CSV row {}", line_idx + 2),
                });
            }
            for (c, cell) in cells.into_iter().enumerate() {
                cols[c].push(cell);
            }
            nrows += 1;
        }
        if nrows == 0 {
            return Err(PdslassoError::ParseError(
                "CSV has header but zero data rows".to_string(),
            ));
        }
        let mut raw_columns = BTreeMap::new();
        for (h, col) in headers.iter().zip(cols) {
            raw_columns.insert(h.clone(), col);
        }
        Ok(Self {
            headers,
            nrows,
            raw_columns,
        })
    }

    /// Extracts a numeric `f64` column by name.
    pub fn f64_column(&self, name: &str) -> Result<Vec<f64>> {
        let raw = self
            .raw_columns
            .get(name)
            .ok_or_else(|| PdslassoError::InvalidInput(format!("CSV missing column '{name}'")))?;
        let mut out = Vec::with_capacity(raw.len());
        for (i, s) in raw.iter().enumerate() {
            let trimmed = s.trim();
            let v: f64 = trimmed.parse().map_err(|_| {
                PdslassoError::ParseError(format!(
                    "column '{name}' row {}: cannot parse '{trimmed}' as f64",
                    i + 1
                ))
            })?;
            if !v.is_finite() {
                return Err(PdslassoError::InvalidInput(format!(
                    "column '{name}' row {} contains non-finite value",
                    i + 1
                )));
            }
            out.push(v);
        }
        Ok(out)
    }

    /// Extracts a categorical/integer ID column mapped to contiguous `0..G` cluster/FE indices.
    pub fn id_column(&self, name: &str) -> Result<Vec<usize>> {
        let raw = self
            .raw_columns
            .get(name)
            .ok_or_else(|| PdslassoError::InvalidInput(format!("CSV missing column '{name}'")))?;
        let mut map: BTreeMap<String, usize> = BTreeMap::new();
        let mut out = Vec::with_capacity(raw.len());
        for s in raw {
            let key = s.trim();
            let next_id = map.len();
            let id = *map.entry(key.to_string()).or_insert(next_id);
            out.push(id);
        }
        Ok(out)
    }
}

fn split_csv_lines(input: &str) -> Vec<String> {
    let mut lines = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = input.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '"' => {
                cur.push(ch);
                if in_quotes && chars.peek() == Some(&'"') {
                    if let Some(q2) = chars.next() {
                        cur.push(q2);
                    }
                } else {
                    in_quotes = !in_quotes;
                }
            }
            '\r' if !in_quotes => {
                if chars.peek() == Some(&'\n') {
                    let _ = chars.next();
                }
                lines.push(std::mem::take(&mut cur));
            }
            '\n' if !in_quotes => {
                lines.push(std::mem::take(&mut cur));
            }
            _ => cur.push(ch),
        }
    }
    if !cur.is_empty() {
        lines.push(cur);
    }
    lines
}

fn parse_csv_row(line: &str) -> Result<Vec<String>> {
    let mut fields = Vec::new();
    let mut cur = String::new();
    let mut in_quotes = false;
    let mut chars = line.chars().peekable();
    let mut at_start = true;
    while let Some(ch) = chars.next() {
        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    let _ = chars.next();
                    cur.push('"');
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push(ch);
            }
        } else if ch == '"' && at_start {
            in_quotes = true;
            at_start = false;
        } else if ch == ',' {
            fields.push(std::mem::take(&mut cur));
            at_start = true;
        } else {
            cur.push(ch);
            at_start = false;
        }
    }
    if in_quotes {
        return Err(PdslassoError::ParseError(
            "unterminated CSV quoted field".to_string(),
        ));
    }
    fields.push(cur);
    Ok(fields)
}
