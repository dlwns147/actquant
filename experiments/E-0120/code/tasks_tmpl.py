"""= E-0099 tasks99.template (copied: importing tasks99 puts the RULER / LongProc repos on sys.path)."""
def template(tok, x):
    return tok.apply_chat_template(x['messages'], tokenize=False, add_generation_prompt=True, enable_thinking=x['think']) + x['prefix']
