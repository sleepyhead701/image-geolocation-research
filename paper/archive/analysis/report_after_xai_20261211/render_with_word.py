"""Render a DOCX through a separate, hidden native Word instance on Windows."""
import argparse
import json
from pathlib import Path
import pythoncom
import win32com.client
import pywintypes


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('input')
    parser.add_argument('output')
    args=parser.parse_args()
    source=Path(args.input).resolve();target=Path(args.output).resolve()
    assert source.exists() and source != target
    target.parent.mkdir(parents=True,exist_ok=True)
    pythoncom.CoInitialize()
    app=None;document=None
    try:
        app=win32com.client.DispatchEx('Word.Application')
        app.Visible=False
        app.DisplayAlerts=0
        app.AutomationSecurity=3
        app.Options.SaveNormalPrompt=False
        app.Options.UpdateLinksAtOpen=False
        document=app.Documents.Open(str(source),ConfirmConversions=False,ReadOnly=True,
                                    AddToRecentFiles=False,Visible=False)
        document.Fields.Update()
        document.Repaginate()
        pages=int(document.ComputeStatistics(2))
        document.ExportAsFixedFormat(str(target),17,OpenAfterExport=False,OptimizeFor=0,
                                    Range=0,Item=0,IncludeDocProps=True,KeepIRM=True,
                                    CreateBookmarks=1,DocStructureTags=True,
                                    BitmapMissingFonts=True,UseISO19005_1=False)
        print(json.dumps({'source':str(source),'pdf':str(target),'pages':pages,'bytes':target.stat().st_size}))
    finally:
        if document is not None:document.Close(SaveChanges=0)
        if app is not None:
            try:app.Quit(SaveChanges=0)
            except pywintypes.com_error as exc:
                # Some Office builds terminate the isolated instance after its last document closes.
                if exc.hresult not in (-2147023170,-2147417848):raise
        pythoncom.CoUninitialize()


if __name__=='__main__':main()
