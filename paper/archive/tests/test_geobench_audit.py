import csv
import json
import pytest
from geofusion.geobench_audit import read_predictions


def toy_rows():
    return [{'relative_path':f'{i}.jpg','sha256':str(i),'label':'A'} for i in range(2)]


def test_journal_keeps_unknown_rank_and_rejects_duplicate_or_partial_commit(tmp_path):
    rows=toy_rows();path=tmp_path/'predictions.jsonl'
    entries=[{'index':i,**row,'image_sha256':row['sha256'],'top_ids':[-1,0,1,2,3]} for i,row in enumerate(rows)]
    content=''.join(json.dumps(e)+'\n' for e in entries);path.write_text(content)
    ranks,_=read_predictions(tmp_path,rows,list('ABCDE'))
    assert ranks==[[-1,0,1,2,3]]*2
    path.write_text(content+json.dumps(entries[0])+'\n')
    with pytest.raises(ValueError,match='duplicated'):read_predictions(tmp_path,rows,list('ABCDE'))
    path.write_text(content.rstrip('\n'))
    with pytest.raises(ValueError,match='uncommitted'):read_predictions(tmp_path,rows,list('ABCDE'))


def test_supervised_csv_is_checked_against_manifest_targets_and_complete_coverage(tmp_path):
    rows=toy_rows();path=tmp_path/'predictions.csv'
    entries=[{'relative_path':row['relative_path'],'true_label':'A','predicted_label':'B',
        'top5_labels':json.dumps(list('BACDE'))} for row in rows]
    def write(values):
        with path.open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(entries[0]));writer.writeheader();writer.writerows(values)
    write(entries);ids,_=read_predictions(tmp_path,rows,list('ABCDE'))
    assert ids==[[1,0,2,3,4]]*2
    entries[0]['true_label']='B';write(entries)
    with pytest.raises(ValueError,match='manifest'):read_predictions(tmp_path,rows,list('ABCDE'))
    write(entries[1:])
    with pytest.raises(ValueError,match='every test image'):read_predictions(tmp_path,rows,list('ABCDE'))


def test_prediction_checksums_and_indices_cannot_be_substituted(tmp_path):
    rows=toy_rows();path=tmp_path/'predictions.jsonl'
    entries=[{'index':i,**row,'image_sha256':row['sha256'],'top_ids':[0,1,2,3,4]} for i,row in enumerate(rows)]
    entries[0]['image_sha256']='another-image'
    path.write_text(''.join(json.dumps(e)+'\n' for e in entries))
    with pytest.raises(ValueError,match='checksum'):read_predictions(tmp_path,rows,list('ABCDE'))
    entries[0]['image_sha256']='0';entries[0]['index']=1
    path.write_text(''.join(json.dumps(e)+'\n' for e in entries))
    with pytest.raises(ValueError,match='index'):read_predictions(tmp_path,rows,list('ABCDE'))
