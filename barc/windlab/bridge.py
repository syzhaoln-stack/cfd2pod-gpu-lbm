"""Atomic JSON output."""
import json,os

def savejson(path,d):
    temp=path.with_suffix('.partial')
    temp.write_text(json.dumps(d,indent=2,allow_nan=False),encoding='utf8')
    # On Windows a concurrent reader can temporarily prevent replacement.
    # Publish the complete file atomically, never rewrite the live JSON in place.
    import time as _clock
    for attempt in range(9):
        try:
            os.replace(temp,path)
            break
        except PermissionError as problem:
            if getattr(problem,'winerror',None) not in (5,32,33) or attempt==8:
                raise
            _clock.sleep(.01*2**attempt)
