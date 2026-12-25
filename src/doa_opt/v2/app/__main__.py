"""Launch the DOA-OPT V2 research simulator on http://127.0.0.1:2204 (local only)."""
import uvicorn

if __name__ == '__main__':
    uvicorn.run('doa_opt.v2.app.server:app', host='127.0.0.1', port=2204, log_level='info')
