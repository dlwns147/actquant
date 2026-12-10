"""E-0091 revision 5 scorers (official LongProc scorers on every returned prediction, truncated ones included; finishing is separate).
html_2k   : longproc_data.eval_html_to_tsv (row-level F1) + recall of the first / second half of the gold rows (tasks91.html_halves).
countdown : longproc_data.eval_countdown (accuracy = final <Solution> validates; partial_accuracy = official search-procedure match).
  Guard: the official validator calls eval() on the model's equation text. A <Solution> block with characters other than digits,
  + - * / = . ( ) and whitespace, or with '**', is scored accuracy 0 without calling eval (the official code would raise NameError /
  crash or compute a power). Counted as 'guarded' in the outputs."""
import contextlib, io, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks91 as T
from longproc.longproc_data import eval_html_to_tsv, eval_countdown, _extract_with_tag
SAFE = re.compile(r'^[0-9+\-*/=.()\s]*$')
trace = lambda t: 'Initial number set' in t or '|- Try' in t     # a search trace by content (the '# Search Procedure' header is often omitted)


def score(it, text):
    if it['task'] == 'html_2k':
        with contextlib.redirect_stdout(io.StringIO()):
            m, info = eval_html_to_tsv(text, dict(reference_output=it['gold'][0]))
        return dict(value=float(m['f1']), precision=float(m['precision']), recall=float(m['recall']), extraction=float(m['extraction_rate']),
                    halves=T.html_halves(info.get('parsed_output'), it['gold'][0]))
    sol = _extract_with_tag(text, 'Solution')
    if sol is not None and (not SAFE.match(sol) or '**' in sol):
        return dict(value=0.0, partial=0.0, extraction=1.0, guarded=True, has_trace=trace(text))
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            m, info = eval_countdown(text, dict(item=dict(nums=it['nums'], target=it['target'], reference_output=it['gold'][0])))
        except (ValueError, ZeroDivisionError, TypeError, IndexError) as e:      # official procedure matcher on malformed text
            pa = None
            with contextlib.redirect_stdout(io.StringIO()):
                try:
                    from longproc.countdown_evaluator import evaluate_countdown_final_solution as F
                    ok = sol is not None and F(it['nums'], it['target'], sol)
                except Exception:
                    ok = False
            return dict(value=float(ok), partial=pa, extraction=float(sol is not None), guarded=False, error=type(e).__name__, has_trace=trace(text))
    return dict(value=float(m['accuracy']), partial=float(m['partial_accuracy']), extraction=float(m['extraction_rate']), guarded=False,
                has_trace=trace(text))
