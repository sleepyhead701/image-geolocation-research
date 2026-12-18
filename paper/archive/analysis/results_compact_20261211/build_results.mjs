import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';

const here=path.dirname(fileURLToPath(import.meta.url));
const root=path.resolve(here,'../..');
const out=path.join(root,'outputs/tong_hop_ket_qua_20261211');
await fs.mkdir(out,{recursive:true});
const data=JSON.parse(await fs.readFile(path.join(here,'workbook_data.json'),'utf8'));
const book=Workbook.create();
const names=['Tong_hop','GeoGuessr','Benchmark_OSV','Tung_seed','Jobs_sau_13_11'];
const sheets=Object.fromEntries(names.map(n=>[n,book.worksheets.add(n)]));
const font='Helvetica Neue',ink='#233B50',muted='#66727D',line='#D8E0E5',pale='#F2F2F2';
const pct=x=>x===null || x===undefined?null:100*x;
const geoRows=new Map(data.geo.map((r,i)=>[r.id,i+8]));
const geoById=new Map(data.geo.map(r=>[r.id,r]));
const refs={};
function setup(s,title,endCol,endRow,widths){
  const range=s.getRange(`A1:${endCol}${endRow}`);
  range.format.font={name:font,size:10,color:ink};
  range.format.verticalAlignment='center';
  range.format.rowHeight=14;
  s.showGridLines=false;
  s.getRange('A:A').format.columnWidth=2.83203125;
  for(const [col,width] of Object.entries(widths))s.getRange(`${col}:${col}`).format.columnWidth=width;
  s.getRange('B2').values=[[title]];
  s.getRange(`B2:${endCol}2`).format.borders={bottom:{style:'thin',color:line}};
  s.getRange('B2').format.font={name:font,size:14,bold:true,color:ink};
  s.getRange('B2').format.rowHeight=24;
  s.getRange('B3').values=[[s.name]];
  s.getRange('B3').format.font.color=muted;
}
function header(s,row,values,start='B'){
  const startIndex=start.charCodeAt(0)-65;
  s.getRangeByIndexes(row-1,startIndex,1,values.length).values=[values];
  const r=s.getRangeByIndexes(row-1,startIndex,1,values.length);
  r.format.fill=pale;r.format.font.bold=true;
  r.format.horizontalAlignment='center';r.format.wrapText=true;r.format.rowHeight=28;
}
function section(s,row,title,end='K'){
  s.getRange(`A${row}`).values=[['x']];s.getRange(`A${row}`).format.font.color='#B5BEC6';
  s.getRange(`B${row}:${end}${row}`).format.fill='#E9EFF3';
  s.getRange(`B${row}`).values=[[title]];s.getRange(`B${row}`).format.font.bold=true;
  s.getRange(`B${row}:${end}${row}`).format.rowHeight=20;
}
function note(s,row,text){s.getRange(`B${row}`).values=[[text]];s.getRange(`B${row}`).format.font={name:font,size:10,italic:true,color:muted};}
function numeric(s,address,format='0.00'){
  s.getRange(address).setNumberFormat(format);s.getRange(address).format.horizontalAlignment='right';
}
function table(s,address,name){const t=s.tables.add(address,true,name);t.showBandedRows=false;t.showFilterButton=true;return t;}

const geo=sheets.GeoGuessr;
setup(geo,'Kết quả pipeline trên GeoGuessr','T',data.geo.length+9,
  {B:24,C:48,D:20,E:7,F:11,G:11,H:11,I:11,J:12,K:11,L:12,M:11,N:12,O:11,P:29,Q:4,R:74,S:3,T:110});
note(geo,5,'Cùng 7.504 ảnh test, 124 đầu ra, Macro-F1 trên 111 nhãn có test. Điểm theo thang 0–100.');
note(geo,6,'SD là độ lệch chuẩn mẫu giữa các seed. Dòng một seed để trống SD. Các bản sao đối chứng đã bỏ khỏi bảng.');
header(geo,7,['ID','Phương pháp','Giai đoạn','Seed #','Top-1 (%)','SD Top-1','Top-5 (%)','SD Top-5','Macro-F1 (%)','SD Macro-F1','F1 1–19 (%)','SD F1 1–19','F1 20–99 (%)','SD F1 20–99','Job']);
header(geo,7,['Ghi chú'],'R');header(geo,7,['Nguồn kết quả'],'T');
const gMatrix=data.geo.map(r=>[r.id,r.name,r.phase,r.seeds,
  pct(r.mean.top1_accuracy),pct(r.sd.top1_accuracy),pct(r.mean.top5_accuracy),pct(r.sd.top5_accuracy),
  pct(r.mean.macro_f1_supported),pct(r.sd.macro_f1_supported),pct(r.mean['macro_f1_1-19']),pct(r.sd['macro_f1_1-19']),
  pct(r.mean['macro_f1_20-99']),pct(r.sd['macro_f1_20-99']),r.job]);
geo.getRange(`B8:P${data.geo.length+7}`).values=gMatrix;
geo.getRange(`R8:R${data.geo.length+7}`).values=data.geo.map(r=>[r.note]);
geo.getRange(`T8:T${data.geo.length+7}`).values=data.geo.map(r=>[r.source]);
numeric(geo,`E8:E${data.geo.length+7}`,'0');numeric(geo,`F8:O${data.geo.length+7}`);
geo.getRange(`C8:D${data.geo.length+7}`).format.wrapText=true;
geo.getRange(`B8:P${data.geo.length+7}`).format.rowHeight=28;
geo.getRange(`R8:T${data.geo.length+7}`).format.wrapText=false;
table(geo,`B7:P${data.geo.length+7}`,'GeoResults');
geo.freezePanes.freezeRows(7);geo.freezePanes.freezeColumns(3);
geo.getRange(`J8:J${data.three_seed_rows+7}`).conditionalFormats.addCustom(`J8=MAX($J$8:$J$${data.three_seed_rows+7})`,{fill:'#E4EEE8',font:{bold:true,color:'#22583D'}});

const bench=sheets.Benchmark_OSV;
setup(bench,'Benchmark và đánh giá OSV','P',32,
 {B:54,C:30,D:8,E:15,F:11,G:11,H:12,I:11,J:13,K:13,L:23,M:90,N:3,O:3,P:110});
note(bench,5,'Các model khác chế độ giám sát. OSV external và OSV-only dùng tập test khác nhau. Không xếp chung điểm.');
section(bench,6,'Benchmark trên cùng GeoGuessr 7.504 test','M');
const bh=['Phương pháp','Tập test','Lượt / seed #','Ảnh test #','Top-1 (%)','Top-5 (%)','Macro-F1 (%)','SD Macro-F1','F1 1–19 (%)','F1 20–99 (%)','Job','Giao thức / giới hạn'];
header(bench,7,bh);header(bench,7,['Nguồn kết quả'],'P');
const bRows=data.benchmark.map((r,i)=>{refs[r.id]={sheet:'Benchmark_OSV',row:i+8};return[r.name,r.dataset,r.seeds,r.samples,pct(r.mean.top1_accuracy),pct(r.mean.top5_accuracy),pct(r.mean.macro_f1_supported),null,pct(r.mean['macro_f1_1-19']),pct(r.mean['macro_f1_20-99']),r.job,r.note];});
bench.getRange(`B8:M${7+bRows.length}`).values=bRows;
bench.getRange(`P8:P${7+bRows.length}`).values=data.benchmark.map(r=>[r.source]);
table(bench,`B7:M${7+bRows.length}`,'BenchmarkResults');
section(bench,19,'OSV: chuyển miền và huấn luyện riêng','M');
header(bench,20,bh);header(bench,20,['Nguồn kết quả'],'P');
const oRows=data.osv.map((r,i)=>{refs[r.id]={sheet:'Benchmark_OSV',row:i+21};return[r.name,r.dataset,r.seeds,r.samples,pct(r.mean.top1_accuracy),pct(r.mean.top5_accuracy),pct(r.mean.macro_f1_supported),pct(r.sd.macro_f1_supported),pct(r.mean['macro_f1_1-19']),pct(r.mean['macro_f1_20-99']),r.job,r.note];});
bench.getRange('B21:M24').values=oRows;bench.getRange('P21:P24').values=data.osv.map(r=>[r.source]);
table(bench,'B20:M24','OSVResults');
numeric(bench,'D8:E24','#,##0');numeric(bench,'F8:K24');
bench.getRange('B8:C24').format.wrapText=true;bench.getRange('M8:M24').format.wrapText=true;
bench.getRange('B8:M16').format.rowHeight=42;bench.getRange('B21:M24').format.rowHeight=42;
bench.getRange('B17:M18').clear({applyTo:'all'});bench.getRange('B19:M20').format.font={name:font,size:10,color:ink,bold:true};
note(bench,27,'Native GeoReasoner sinh một quốc gia nên không có Top-5. Ô trống là không áp dụng, không phải 0 điểm.');
note(bench,28,'Likelihood124 và việc ghép adapter/template được khai báo trong giao thức; không coi là bản tái lập nguyên trạng.');
note(bench,29,'OSV external chấm 167.048 ảnh không train thêm; OSV-only train từ pretrained trên 100k/10k/10k.');
bench.freezePanes.freezeRows(7);bench.freezePanes.freezeColumns(2);

const seeds=sheets.Tung_seed;
setup(seeds,'Kết quả từng seed và dấu vết dự đoán','N',data.seed_records.length+8,
 {B:34,C:80,D:9,E:15,F:12,G:12,H:13,I:13,J:13,K:5,L:110,M:75,N:75});
note(seeds,5,'278 tệp metric đã kiểm toán: gồm cả bản sao tham chiếu và các track. Không phải 278 mô hình huấn luyện độc lập.');
note(seeds,6,'Giá trị gốc là tỷ lệ 0–1, hiển thị %. Hash nhận diện bản dự đoán trùng nhau; mỗi dòng giữ nguồn vật lý.');
header(seeds,7,['Tập đánh giá','Nhánh / đường dẫn run','Seed','Ảnh test #','Top-1','Top-5','Macro-F1','F1 1–19','F1 20–99']);
header(seeds,7,['Tệp metric nguồn','SHA256 dự đoán','SHA256 metric'],'L');
const seedValues=data.seed_records.map(a=>{
  const tail=a.path.split('/runs/')[1]??a.path;
  const seed=tail.match(/seed_(\d+)/)?.[1]??(tail.startsWith('consistency_pilot_') || tail.startsWith('geographic_cue_pilot_')?'406':'—');
  const isOSV=tail.includes('osv');
  const dataset=isOSV?(a.samples===167048?'OSV external 167.048':'OSV-only 10.000'):'GeoGuessr 7.504';
  return[dataset,tail.replace(/\/metrics.json$/,''),seed,a.samples,...data.fields.map(f=>a.recomputed[f])];
});
seeds.getRange(`B8:J${data.seed_records.length+7}`).values=seedValues;
seeds.getRange(`L8:N${data.seed_records.length+7}`).values=data.seed_records.map(a=>[a.path,a.predictions_sha256,a.metrics_sha256]);
numeric(seeds,`E8:E${data.seed_records.length+7}`,'#,##0');numeric(seeds,`F8:J${data.seed_records.length+7}`,'0.00%');
table(seeds,`B7:J${data.seed_records.length+7}`,'SeedResults');
seeds.freezePanes.freezeRows(7);seeds.freezePanes.freezeColumns(3);

const jobs=sheets.Jobs_sau_13_11;
setup(jobs,'Lịch sử job sau báo cáo 13/11','L',data.jobs.length+8,
 {B:12,C:68,D:21,E:12,F:25,G:25,H:17,I:18,J:4,K:100,L:110});
note(jobs,5,'82 job thuộc dự án sau mốc. Thời gian theo server UTC+7. Job chuẩn bị COMPLETED không đồng nghĩa benchmark hoàn tất.');
note(jobs,6,'308696 và 322256 là lần đầu và phục hồi cùng thí nghiệm. Job 308698 còn hold, chưa có kết quả.');
header(jobs,7,['Job','Nội dung','Trạng thái','Exit','Bắt đầu','Kết thúc','Elapsed','Walltime']);
header(jobs,7,['WorkDir','SubmitLine'],'K');
// Excel dates have no timezone; preserve the server's wall-clock fields.
const dates=x=>!x || x==='Unknown' || x==='None'?null:Date.parse(x+'Z')/86400000+25569;
jobs.getRange(`B8:I${data.jobs.length+7}`).values=data.jobs.map(j=>[j.JobIDRaw,j.purpose,j.State.split(' ')[0],j.ExitCode,dates(j.Start),dates(j.End),j.Elapsed,j.Timelimit]);
jobs.getRange(`K8:L${data.jobs.length+7}`).values=data.jobs.map(j=>[j.WorkDir,j.SubmitLine]);
jobs.getRange(`F8:G${data.jobs.length+7}`).setNumberFormat('dd/mm/yy hh:mm');
jobs.getRange(`C8:D${data.jobs.length+7}`).format.wrapText=true;
jobs.getRange(`B8:I${data.jobs.length+7}`).format.rowHeight=28;
table(jobs,`B7:I${data.jobs.length+7}`,'JobLedger');
jobs.freezePanes.freezeRows(7);jobs.freezePanes.freezeColumns(3);

const s=sheets.Tong_hop;
setup(s,'Tổng hợp kết quả phân loại quốc gia','K',76,
 {B:46,C:7,D:11,E:11,F:12,G:10,H:12,I:12,J:13,K:40});
s.tabColor=ink;
s.getRange('B5').values=[['Macro-F1 cao nhất, trung bình ba seed (%)']];
s.getRange('I5').formulas=[[`=MAX(GeoGuessr!J8:J${data.three_seed_rows+7})`]];
s.getRange('J5').formulas=[[`=I5-GeoGuessr!J${geoRows.get('baseline')}`]];
s.getRange('K5').values=[['điểm % so baseline phát hành']];
numeric(s,'I5');numeric(s,'J5','+0.00;-0.00;0.00');
s.getRange('I5:J5').format.font.bold=true;
s.getRange('B6').formulas=[[`="Cấu hình: "&INDEX(GeoGuessr!C8:C${data.three_seed_rows+7},MATCH(I5,GeoGuessr!J8:J${data.three_seed_rows+7},0))`]];
const stamp=new Date(data.fresh_check.checked_at_utc).toLocaleString('en-GB',{timeZone:'Asia/Bangkok',hour12:false});
note(s,8,`Kiểm tra server: ${stamp} (UTC+7). Không có kết quả mới sau báo cáo tổng hợp 11/12.`);
note(s,9,'Cùng GeoGuessr 7.504 test. Điểm theo thang 0–100. SD là độ lệch chuẩn mẫu giữa seed.');
const headings=['Phương pháp','Seed #','Top-1 (%)','Top-5 (%)','Macro-F1 (%)','SD Macro-F1','F1 1–19 (%)','F1 20–99 (%)','Δ MF1 (điểm %)','Vai trò / lưu ý'];
header(s,11,headings);
function geoSummary(id,row,caption){
  const r=geoRows.get(id),src=`GeoGuessr!`;
  s.getRange(`B${row}:I${row}`).formulas=[[`${'='}${src}C${r}`,`=${src}E${r}`,`=${src}F${r}`,`=${src}H${r}`,`=${src}J${r}`,
    geoById.get(id).seeds===1?'="n.a."':`=${src}K${r}`,`=${src}L${r}`,`=${src}N${r}`]];
  s.getRange(`J${row}`).formulas=[[`=F${row}-GeoGuessr!J${geoRows.get('baseline')}`]];
  s.getRange(`K${row}`).values=[[caption]];
  s.getRange(`B${row}:K${row}`).format.rowHeight=14;
  s.getRange(`B${row}:B${row}`).format.wrapText=true;s.getRange(`K${row}`).format.wrapText=true;
  numeric(s,`C${row}`,'0');numeric(s,`D${row}:I${row}`);numeric(s,`J${row}`,'+0.00;-0.00;0.00');
}
const captions={full_final:'Mean cao nhất; một mô hình mỗi seed',xai_dense:'Điểm test nhánh XAI, không phải nhánh val chọn',uniform_dense:'Đối chứng pooling đều',extra_e2:'Đối chứng thêm crop',kmeans_final:'LT-Soups đã học lại classifier/rerank',clahe_crops:'Tăng nhẹ; chưa có kiểm định riêng',baseline:'Mốc so sánh chính, tái lập ba seed',lora_rerank23357:'Kết quả lần đầu, nguồn riêng',linear_la_rerank:'Đối chứng đổi classifier',old_lora672:'Mốc tốt nhất báo cáo 13/11',old_rerank504:'Mốc cũ cùng split',old_lora504:'Mốc cũ cùng split',old_frozen672:'Encoder cố định',old_ref336:'Đối chứng đầu trên split mới'};
data.summary_ids.forEach((id,i)=>geoSummary(id,12+i,captions[id]));
s.getRange('B12:K12').format.font.bold=true;s.getRange('B12:K12').format.fill='#E4EEE8';
note(s,27,'XAI: validation chọn finer_xai_fusion, đạt 64,09%. Xai_dense và uniform_dense là các nhánh riêng.');
note(s,28,'Một seed uniform_dense đạt 65,96%, cao hơn 65,29%; trung bình ba seed của uniform_dense là 64,92%.');
note(s,29,'Điểm test đã được xem qua nhiều thử nghiệm. Mức tăng chưa thay thế kiểm chứng trên một tập độc lập.');
section(s,31,'Pilot một seed: đối chiếu riêng, không xếp hạng cùng mean ba seed');
header(s,32,headings);
['pilot_base','pilot_cr','release406','pilot_cue'].forEach((id,i)=>geoSummary(id,33+i,
 id==='pilot_cr'?'So với baseline cùng job: −0,03 điểm MF1':id==='pilot_cue'?'So với release406: +0,27 điểm MF1':id==='pilot_base'?'Đối chứng consistency, job 322883':'Đối chứng cue đọc từ kết quả cũ'));
// Pilot differences use the correct matched single-seed comparator.
s.getRange('J33').values=[[null]];s.getRange('J34').formulas=[['=F34-F33']];
s.getRange('J35').values=[[null]];s.getRange('J36').formulas=[['=F36-F35']];
note(s,38,'Consistency và cue là hai nhánh khác nhau. Cue không huấn luyện lại baseline. SD không có với một seed.');
section(s,40,'Benchmark cùng GeoGuessr, khác chế độ giám sát');header(s,41,headings);
s.getRange('C41').values=[['Lượt #']];
const briefBench=['zs','qwen4','qwen8','gr_ll_new','llava'];
function externalSummary(id,row,kind){
  const q=refs[id],src=`${q.sheet}!`,r=q.row;
  const obj=[...data.benchmark,...data.osv].find(x=>x.id===id);
  s.getRange(`B${row}:I${row}`).formulas=[[`=${src}B${r}`,`=${src}D${r}`,`=${src}F${r}`,`=${src}G${r}`,`=${src}H${r}`,
   obj.seeds===1?'="n.a."':`=${src}I${r}`,`=${src}J${r}`,`=${src}K${r}`]];
  s.getRange(`K${row}`).values=[[kind]];
  s.getRange(`B${row}:K${row}`).format.rowHeight=14;s.getRange(`B${row}`).format.wrapText=true;s.getRange(`K${row}`).format.wrapText=true;
  numeric(s,`C${row}`,'0');numeric(s,`D${row}:I${row}`);
}
briefBench.forEach((id,i)=>externalSummary(id,42+i,id==='gr_ll_new'?'Ranking 124 nhãn do nhóm bổ sung':'Chưa fine-tune trên GeoGuessr train'));
note(s,48,'Benchmark: mỗi model một lượt đánh giá. Khác chế độ giám sát/compute; đủ 9 track ở Benchmark_OSV.');
section(s,50,'OSV: trình bày riêng theo tập test');header(s,51,headings);
data.osv.forEach((r,i)=>externalSummary(r.id,52+i,r.dataset));
note(s,57,'Hai tập OSV có kích thước và chế độ train khác nhau. Không dùng để xếp hạng trực tiếp với GeoGuessr.');
section(s,59,'Các nhánh chưa có kết quả full-test');
header(s,60,['Nhánh','Trạng thái'],'B');
s.getRange('B61:C64').values=[['LT-Soups Random, job 308698','HOLD'],['Chiến dịch 15 pipeline, 311672/311674','HỦY'],['Qwen3-VL-2B, job 91726','414 ảnh'],['PLONK','CPU']];
s.getRange('D61').values=[['Chưa huấn luyện, chưa có điểm.']];
s.getRange('D62').values=[['Hủy trước chạy, không có bảng benchmark hoàn tất cho 15 pipeline.']];
s.getRange('D63').values=[['Chỉ 414 ảnh, không đưa vào so sánh full-test 7.504 ảnh.']];
s.getRange('D64').values=[['Mới kiểm checkpoint/sampler CPU, chưa chấm full-test GPU.']];
s.getRange('B61:B64').format.wrapText=true;s.getRange('B61:K64').format.rowHeight=14;
s.getRange('C61:C64').format.horizontalAlignment='right';
note(s,67,'Phạm vi: giữ 5 mốc của báo cáo 13/11, toàn bộ biến thể mới có điểm trong các đợt sau mốc và pilot mới.');
note(s,68,`GeoGuessr có ${data.geo.length} dòng; Benchmark_OSV có ${data.benchmark.length} benchmark và ${data.osv.length} OSV; Tung_seed giữ ${data.seed_records.length} tệp đã kiểm toán.`);
note(s,69,'Nguồn nằm cạnh dữ liệu ở các tab chi tiết. Jobs_sau_13_11 giữ 82 job, kể cả chuẩn bị, lỗi, hủy và phục hồi.');
note(s,70,'Năm chỉ số: Top-1, Top-5, Macro-F1, F1 nhóm 1–19 và 20–99 ảnh/lớp. Nhóm theo toàn dataset GeoGuessr gốc.');
note(s,71,'Không cộng các bản sao tham chiếu hoặc các allocation phục hồi thành thí nghiệm mới.');
s.freezePanes.freezeRows(11);s.freezePanes.freezeColumns(2);
book.recalculate();
const overview=await book.inspect({kind:'region',sheetId:'Tong_hop',range:'B5:K14',maxChars:4500,tableMaxRows:10,tableMaxCols:10});
await fs.writeFile(path.join(here,'artifact_inspection.ndjson'),overview.ndjson);
const errors=await book.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:30},maxChars:2000});
await fs.writeFile(path.join(here,'artifact_errors.ndjson'),errors.ndjson);
const filename=path.join(out,'Tong_hop_ket_qua_GeoGuessr_20261211.xlsx');
const blob=await SpreadsheetFile.exportXlsx(book);await blob.save(filename);
const previews=[['Tong_hop','B2:K29'],['Tong_hop','B31:K57'],['Tong_hop','B59:K71'],['GeoGuessr','B2:P14'],['GeoGuessr','B43:P54'],['Benchmark_OSV','B2:M16'],['Benchmark_OSV','B19:M29'],['Tung_seed','B2:J16'],['Jobs_sau_13_11','B2:I16']];
for(let i=0;i<previews.length;i++){
  const [sheetName,range]=previews[i];
  const image=await book.render({sheetName,range,scale:1.4,format:'png'});
  await fs.writeFile(path.join(here,`preview_${i+1}_${sheetName}.png`),new Uint8Array(await image.arrayBuffer()));
}
await fs.writeFile(path.join(here,'build_receipt.json'),JSON.stringify({filename,geoRows:Object.fromEntries(geoRows),refs,previews,rows:{GeoGuessr:data.geo.length,Benchmark:data.benchmark.length,OSV:data.osv.length,seedFiles:data.seed_records.length,jobs:data.jobs.length}},null,2));
console.log(JSON.stringify({filename,geoResults:data.geo.length,benchmark:data.benchmark.length,osv:data.osv.length,previews:previews.length}));
