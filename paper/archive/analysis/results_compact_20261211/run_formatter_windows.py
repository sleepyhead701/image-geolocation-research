"""Run the supplied formatter on Windows, where POSIX fchmod is absent."""
import os,runpy,sys
if not hasattr(os,'fchmod'):
    # Newly created temporary files retain their Windows directory ACLs.
    os.fchmod=lambda descriptor,mode:None
tool='C:/Users/RESEARCHER/.codex/plugins/cache/openai-primary-runtime/spreadsheets/26.1209.12334/skills/spreadsheets/container_tools/set_default_font.py'
sys.path.insert(0,os.path.dirname(tool))
sys.argv=[tool,*sys.argv[1:]]
runpy.run_path(tool,run_name='__main__')
