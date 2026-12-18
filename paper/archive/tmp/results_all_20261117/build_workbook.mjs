import fs from 'node:fs/promises';
import assert from 'node:assert/strict';
import {Workbook, SpreadsheetFile} from '@oai/artifact-tool';

const ROOT='F:/geoguessr';
const WORK=`${ROOT}/tmp/results_all_20261117`;
const OUT=`${ROOT}/outputs/tong_hop_ket_qua_20261117`;
const data=JSON.parse(await fs.readFile(`${WORK}/normalized.json`,'utf8'));
const wb=Workbook.create();
const summary=wb.worksheets.add('Cao_nhat');
const configs=wb.worksheets.add('Cau_hinh');
const seeds=wb.worksheets.add('Tung_luot');
const colors={ink:'#182B3A',navy:'#244A67',light:'#EFF4F8',green:'#DCEFE4',line:'#C7D3DC',gray:'#566574'};
const metrics=['top1_accuracy','top5_accuracy','macro_f1_supported','rare','mid'];
const titles=['Top-1','Top-5','Macro-F1','Macro-F1 nhóm 1–19','Macro-F1 nhóm 20–99'];
const valueOrNA=value=>value===null||value===undefined?'n.a.':value;

function base(sheet,range){
  sheet.showGridLines=false;
  sheet.getRange(range).format.font={name:'Arial',size:10,color:colors.ink};
  sheet.getRange(range).format.verticalAlignment='center';
  sheet.getRange(range).format.rowHeight=25;
}
function header(sheet,address){
  sheet.getRange(address).format={fill:colors.navy,font:{name:'Arial',size:10,bold:true,color:'#FFFFFF'},
    horizontalAlignment:'center',verticalAlignment:'center',wrapText:true};
  sheet.getRange(address).format.rowHeight=38;
}
function stripe(sheet,start,end,last){
  for(let row=start;row<=end;row++) if((row-start)%2===1) sheet.getRange(`A${row}:${last}${row}`).format.fill=colors.light;
}
function width(sheet,col,size){sheet.getRange(`${col}:${col}`).format.columnWidth=size;}
function title(sheet,address,text){
  sheet.getRange(address).values=[[text]];
  sheet.getRange(address).format.font={name:'Arial',size:14,bold:true,color:colors.ink};
  sheet.getRange(address).format.rowHeight=28;
}

const configHeaders=['Mã cấu hình','Split','Cấu hình','Job','Số lượt','Ảnh test','Top-1','Top-5','Macro-F1',
  'F1 nhóm 1–19','F1 nhóm 20–99','Std Top-1','Std Top-5','Std Macro-F1','Std F1 1–19','Std F1 20–99',
  'Encoder','Đầu vào','Classifier','Giai đoạn','Seed','Nguồn metric','SHA256 nguồn','Ghi chú','SHA256 manifest'];
const configRows=data.aggregates.map(r=>[r.id,r.split,r.model,r.job,r.runs,r.samples,
  ...metrics.map(k=>valueOrNA(r[k])),...metrics.map(k=>valueOrNA(r[k+'_std'])),
  r.encoder,r.size,r.classifier,r.stage,r.seeds,r.source,r.source_sha256,r.note,r.manifest]);
const configLast=configRows.length+1;
base(configs,`A1:Y${configLast}`);
configs.getRange(`A1:Y${configLast}`).values=[configHeaders,...configRows];
header(configs,'A1:Y1');stripe(configs,2,configLast,'Y');
for(const [col,size] of Object.entries({A:13,B:14,C:72,D:11,E:9,F:11,G:12,H:12,I:12,J:13,K:13,
  L:12,M:12,N:12,O:12,P:12,Q:23,R:28,S:42,T:40,U:20,V:110,W:80,X:85,Y:80}))width(configs,col,size);
configs.getRange(`C2:C${configLast}`).format.wrapText=true;
configs.getRange(`A2:Y${configLast}`).format.rowHeight=40;
configs.getRange(`G2:P${configLast}`).setNumberFormat('0.00%');
configs.getRange(`G2:P${configLast}`).format.horizontalAlignment='right';
configs.getRange(`D2:F${configLast}`).format.horizontalAlignment='center';
configs.freezePanes.freezeRows(1);configs.freezePanes.freezeColumns(3);
const configTable=configs.tables.add(`A1:Y${configLast}`,true,'AllConfigurations');
configTable.showFilterButton=true;

const runHeaders=['Mã lượt','Mã cấu hình','Split','Cấu hình','Job','Seed','Epoch chọn','Ảnh test',
  'Top-1','Top-5','Macro-F1','F1 nhóm 1–19','F1 nhóm 20–99','Nguồn metric','SHA256 nguồn','SHA256 checkpoint'];
const runRows=data.individual.map(r=>[r.id,r.configuration_id,r.split,r.model,r.job,valueOrNA(r.seed),
  valueOrNA(r.epoch),r.samples,...metrics.map(k=>valueOrNA(r[k])),r.source,r.source_sha256,r.checkpoint]);
const runLast=runRows.length+1;
base(seeds,`A1:P${runLast}`);seeds.getRange(`A1:P${runLast}`).values=[runHeaders,...runRows];
header(seeds,'A1:P1');stripe(seeds,2,runLast,'P');
for(const [col,size] of Object.entries({A:12,B:13,C:14,D:72,E:11,F:9,G:12,H:11,I:12,J:12,K:12,L:13,M:13,N:110,O:80,P:80}))width(seeds,col,size);
seeds.getRange(`D2:D${runLast}`).format.wrapText=true;
seeds.getRange(`A2:P${runLast}`).format.rowHeight=40;
seeds.getRange(`I2:M${runLast}`).setNumberFormat('0.00%');
seeds.getRange(`I2:M${runLast}`).format.horizontalAlignment='right';
seeds.getRange(`E2:H${runLast}`).format.horizontalAlignment='center';
seeds.freezePanes.freezeRows(1);seeds.freezePanes.freezeColumns(4);
seeds.tables.add(`A1:P${runLast}`,true,'IndividualRuns').showFilterButton=true;

base(summary,'A1:F45');summary.tabColor=colors.navy;
for(const [col,size] of Object.entries({A:26,B:15,C:15,D:82,E:12,F:12}))width(summary,col,size);
title(summary,'A2','Kết quả phân loại quốc gia cao nhất');
summary.getRange('A3').values=[['Split mới có 7.504 ảnh test. Cực đại chính tính từ trung bình ba seed.']];
summary.getRange('A4').values=[['124 đầu ra. Macro-F1 lấy trung bình trên 111 nhãn có ảnh test. Ngày tổng hợp 17/11/2026.']];
summary.getRange('A3:F4').format.font={name:'Arial',size:10,color:colors.gray};
const newIndices=data.aggregates.map((r,i)=>r.split==='Mới 7504'?i+2:null).filter(x=>x!==null);
const oldIndices=data.aggregates.map((r,i)=>r.split==='Cũ 7502'?i+2:null).filter(x=>x!==null);
const bounds={new:[Math.min(...newIndices),Math.max(...newIndices)],old:[Math.min(...oldIndices),Math.max(...oldIndices)]};
assert(data.aggregates.filter(r=>r.split==='Mới 7504').every(r=>r.runs===3));
function winnerRows(start,first,last,expected,seedMode=false){
  const refSheet=seedMode?'Tung_luot':'Cau_hinh';
  const metricColumns=seedMode?['I','J','K','L','M']:['G','H','I','J','K'];
  const sourceLabel=seedMode?'D':'C';
  const jobColumn=seedMode?'E':'D';
  const nColumn=seedMode?'B':'E';
  const sdColumns=seedMode?['F','F','F','F','F']:['L','M','N','O','P'];
  for(let i=0;i<5;i++){
    const row=start+i;
    const vals=`'${refSheet}'!$${metricColumns[i]}$${first}:$${metricColumns[i]}$${last}`;
    const lookup=col=>`=INDEX('${refSheet}'!$${col}$${first}:$${col}$${last},MATCH(B${row},${vals},0))`;
    summary.getRange(`A${row}`).values=[[titles[i]]];
    summary.getRange(`B${row}`).formulas=[[`=MAX(${vals})`]];
    summary.getRange(`C${row}`).formulas=[[lookup(sdColumns[i])]];
    summary.getRange(`D${row}`).formulas=[[lookup(sourceLabel)]];
    summary.getRange(`E${row}`).formulas=[[lookup(jobColumn)]];
    summary.getRange(`F${row}`).formulas=[[lookup(nColumn)]];
  }
  stripe(summary,start,start+4,'F');
  summary.getRange(`B${start}:B${start+4}`).setNumberFormat('0.00%');
  summary.getRange(`C${start}:C${start+4}`).setNumberFormat(seedMode?'0':'0.00%');
  summary.getRange(`B${start}:C${start+4}`).format.horizontalAlignment='right';
  summary.getRange(`D${start}:D${start+4}`).format.wrapText=true;
  summary.getRange(`E${start}:F${start+4}`).format.horizontalAlignment='center';
  summary.getRange(`A${start}:F${start+4}`).format.rowHeight=48;
}
summary.getRange('A6:F6').values=[['Chỉ số','Cao nhất','Độ lệch chuẩn','Cấu hình đạt cực đại','Job','Số lượt']];
header(summary,'A6:F6');
winnerRows(7,...bounds.new,data.best['Mới 7504']);
summary.getRange('A13').values=[['Nhóm 1–19 chỉ có 36 ảnh test; nhóm 20–99 có 269 ảnh test.']];
summary.getRange('A14').values=[['Mỗi dòng có thể thuộc một cấu hình khác. Đây là cực đại quan sát trên test, không thay cho chọn mô hình bằng validation.']];
summary.getRange('A15').values=[['XAI chỉ giải thích dự đoán trên 16 ảnh; không tạo một cấu hình phân loại hoặc điểm test mới.']];
summary.getRange('A16').values=[['Job 26051: validation chọn LA τ = 0,5 cho frozen và τ = 0,25 cho LoRA; cực đại phía trên chỉ mô tả test.']];
summary.getRange('A13:F16').format.font={name:'Arial',size:10,color:colors.gray};
title(summary,'A17','Split cũ được trình bày riêng');
summary.getRange('A18').values=[['7.502 ảnh test; nhóm 1–19 có 36 ảnh, nhóm 20–99 có 267 ảnh. Không so trực tiếp với split mới.']];
summary.getRange('A20:F20').values=[['Chỉ số','Cao nhất','Độ lệch chuẩn','Cấu hình đạt cực đại','Job','Số lượt']];
header(summary,'A20:F20');
winnerRows(21,...bounds.old,data.best['Cũ 7502']);
summary.getRange('A27').values=[[`Đã tổng hợp ${data.aggregates.length} nhóm cấu hình và ${data.individual.length} bản ghi đánh giá. Chi tiết và nguồn nằm ở hai tab sau.`]];
summary.getRange('A28').values=[['Bảng tham khảo dưới đây lấy từng seed riêng lẻ; không dùng thay trung bình ba seed ở bảng chính.']];
title(summary,'A30','Cực đại từng seed trên split mới');
summary.getRange('A32:F32').values=[['Chỉ số','Điểm từng seed','Seed','Cấu hình','Job','Mã cấu hình']];
header(summary,'A32:F32');
const newRuns=data.individual.map((r,i)=>r.split==='Mới 7504'?i+2:null).filter(x=>x!==null);
winnerRows(33,Math.min(...newRuns),Math.max(...newRuns),data.seed_best,true);
summary.getRange('A39').values=[['Cau_hinh: trung bình và độ lệch chuẩn mẫu theo nhóm cấu hình. Tung_luot: từng seed hoặc một lượt đánh giá.']];
summary.getRange('A40').values=[['Các đối chứng tái dùng checkpoint vẫn ghi rõ giai đoạn; không coi chúng là những lần huấn luyện độc lập mới.']];
summary.getRange('A41').values=[['n.a. là không có số liệu tương ứng, không phải 0. Các tỷ lệ được lưu dạng số và hiển thị phần trăm.']];
summary.getRange('A42').values=[['Smoke test, validation, mAP detector và thống kê che ảnh XAI không tham gia bảng xếp hạng phân loại test.']];
summary.getRange('A43').values=[['F1 nhóm hiếm: linear LA τ = 0,5 đạt 41,74% ± 4,56 điểm; rerank đạt 41,21% ± 1,60 điểm. Chưa xác nhận khác biệt ổn định.']];
summary.getRange('A27:F28').format.font={name:'Arial',size:10,color:colors.gray};
summary.getRange('A39:F43').format.font={name:'Arial',size:10,color:colors.gray};

// Verify a changed source metric changes both MAX and its configuration lookup, then restore.
const original=configs.getRange(`I${bounds.new[0]}`).values[0][0];
configs.getRange(`I${bounds.new[0]}`).values=[[.999]];
wb.recalculate();
assert(Math.abs(summary.getRange('B9').values[0][0]-.999)<1e-12);
assert.equal(summary.getRange('D9').values[0][0],data.aggregates[0].model);
configs.getRange(`I${bounds.new[0]}`).values=[[original]];
wb.recalculate();
for(const [name,start] of [['Mới 7504',7],['Cũ 7502',21]]){
  for(let i=0;i<5;i++){
    const expected=data.best[name][i];
    assert(Math.abs(summary.getRange(`B${start+i}`).values[0][0]-expected[metrics[i]])<1e-12);
  }
}
for(let i=0;i<5;i++)assert(Math.abs(summary.getRange(`B${33+i}`).values[0][0]-data.seed_best[i][metrics[i]])<1e-12);
const inspection=await wb.inspect({kind:'table',range:'Cao_nhat!A6:F11',include:'values,formulas',tableMaxRows:6,tableMaxCols:6,maxChars:5000});
console.log(inspection.ndjson);
const errors=await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:20},maxChars:1800});
await fs.writeFile(`${WORK}/formula_errors.ndjson`,errors.ndjson);
console.log(errors.ndjson);
await fs.mkdir(OUT,{recursive:true});
for(const [sheet,range,file] of [['Cao_nhat','A1:F44','summary_preview'],['Cau_hinh','A1:K16','configurations_preview'],['Tung_luot','A1:M13','runs_preview']]){
  const preview=await wb.render({sheetName:sheet,range,scale:1.4,format:'png'});
  await fs.writeFile(`${WORK}/${file}.png`,new Uint8Array(await preview.arrayBuffer()));
}
const output=await SpreadsheetFile.exportXlsx(wb);
const file=`${OUT}/Tong_hop_tat_ca_ket_qua_20261117.xlsx`;
await output.save(file);
await fs.writeFile(`${WORK}/verification.json`,JSON.stringify({file,configurations:data.aggregates.length,
  individualRecords:data.individual.length,sourceCrossChecks:data.cross_checks,formulaSourceChangeTest:true,
  newWinners:data.best['Mới 7504'].map(r=>({metric:r.metric,model:r.model,value:r[r.field],std:r[r.field+'_std'],job:r.job}))},null,2));
console.log(JSON.stringify({file,configurations:data.aggregates.length,individualRecords:data.individual.length}));
