// HybridRSC benchmark results (Tables 1, 2, 3, 5 and Figure 3).
// Table 2: name, family, params (M), acc (%), macro-F1 (%), gpuB1 (ms), gpuB32 (img/s), e2e (ms), mem (MiB).
window.researchData = {
models: [
['MobileViT-XXS','MobileViT',.960,88.89,85.61,2.831,2901,5.86,435.7],
['EdgeNeXt-XXS','EdgeNeXt',1.163,90.75,88.07,2.509,3169,5.35,295.6],
['RSPNet-S','RSPNet',1.515,91.38,88.77,5.911,2717,9.44,424.8],
['HybridRSC-T','HybridRSC',1.537,91.72,89.21,2.308,5756,5.26,289.9],
['MobileViT-XS','MobileViT',1.943,90.31,87.42,6.138,1352,6.27,1027.5],
['EdgeNeXt-XS','EdgeNeXt',2.149,91.86,89.50,3.003,3332,5.89,365.7],
['RSPNet-M','RSPNet',2.292,91.85,89.37,6.055,2548,9.70,486.7],
['HybridRSC-S','HybridRSC',2.206,92.18,89.80,2.337,5222,5.23,292.5],
['ConvNeXt V2-Atto','ConvNeXt V2',3.396,91.92,89.52,2.063,2445,4.99,560.4],
['RSPNet-L','RSPNet',3.877,92.05,89.72,7.164,1959,10.90,550.2],
['EfficientNet-B0','EfficientNet',4.042,92.54,90.26,3.071,2126,5.92,838.7],
['ConvNeXt V2-Femto','ConvNeXt V2',4.859,91.95,89.62,2.129,1959,5.03,660.9],
['MobileViT-S','MobileViT',4.955,91.22,88.50,3.013,1001,5.95,1039.0],
['EdgeNeXt-Small','EdgeNeXt',5.290,92.26,89.94,5.191,2132,5.94,514.5],
['HybridRSC-M','HybridRSC',3.906,92.64,90.42,2.429,4324,5.33,311.3],
['EfficientNetV2-B0','EfficientNetV2',5.893,92.71,90.47,4.043,2262,7.19,588.6],
['EfficientNet-B1','EfficientNet',6.548,92.66,90.45,7.879,1433,8.44,849.0],
['EfficientNetV2-B1','EfficientNetV2',6.895,92.70,90.53,4.879,1772,8.30,592.5],
['LeViT-128S','LeViT',7.028,91.64,89.15,3.357,4899,6.33,217.5],
['EfficientNet-B2','EfficientNet',7.739,92.62,90.49,8.832,1295,9.80,852.9],
['LeViT-128','LeViT',8.465,92.02,89.72,4.093,4021,7.37,225.9],
['ConvNeXt V2-Pico','ConvNeXt V2',8.567,91.92,89.59,2.477,1453,5.40,857.8],
['EfficientNetV2-B2','EfficientNetV2',8.725,92.82,90.70,8.980,1295,12.52,843.5],
['LeViT-192','LeViT',10.198,92.16,89.81,4.123,3280,7.31,279.7],
['HybridRSC-L','HybridRSC',8.754,92.94,90.82,2.632,2812,5.57,330.3]
].map(([name,family,params,acc,f1,gpuB1,gpuB32,e2e,mem])=>({name,family,params,acc,f1,gpuB1,gpuB32,e2e,mem})),
// Table 5: B1 latency means/SD (ms) and B32 throughput (img/s) across three sessions.
runtime:[
{name:'HybridRSC-T',eager:2.485,compiled:.845,sdE:.054,sdC:.006,b32E:5868,b32C:7025,note:'Fastest HybridRSC variant under both eager and compiled execution.'},
{name:'HybridRSC-S',eager:2.494,compiled:.876,sdE:.066,sdC:.001,b32E:5230,b32C:6324,note:'Sub-millisecond compiled B1 with 92.18% official-test accuracy.'},
{name:'HybridRSC-M',eager:2.552,compiled:.964,sdE:.072,sdC:.001,b32E:4329,b32C:5048,note:'A three-view road patch in under a millisecond on the measured RTX 5090 setup.'},
{name:'HybridRSC-L',eager:2.745,compiled:1.486,sdE:.089,sdC:.014,b32E:2804,b32C:3146,note:'Highest accuracy across 25 models with 81.1% lower compiled B1 latency than EfficientNetV2-B2.'},
{name:'RSPNet-L',eager:7.391,compiled:1.970,sdE:.255,sdC:.011,b32E:1955,b32C:836,note:'Compilation lowers B1 latency, but B32 throughput drops from 1,955 to 836 img/s.'},
{name:'EfficientNet-B0',eager:3.036,compiled:1.701,sdE:.025,sdC:.017,b32E:2130,b32C:2743,note:'Closest M-tier recognition baseline; HybridRSC-M lowers compiled B1 latency by 43.3%.'},
{name:'EfficientNetV2-B2',eager:9.099,compiled:7.864,sdE:.043,sdC:.005,b32E:1289,b32C:1409,note:'Closest L-tier recognition baseline; requires 5.3× HybridRSC-L’s compiled B1 latency.'},
{name:'Mamba + Attention (B)',eager:3.753,compiled:1.100,sdE:.073,sdC:.002,b32E:4055,b32C:4739,note:'M-scale Mamba control; HybridRSC-M is 12.4% faster in compiled B1 with 6.5% higher B32 throughput.'},
{name:'All gated CNN (E)',eager:2.648,compiled:.891,sdE:.081,sdC:.010,b32E:4648,b32C:5570,note:'Drops attention for 8.1% faster compiled B1 than M, at a 0.79 pp validation Macro-F1 cost.'}
],
// Tables 1 and 3: parameters, GFLOPs, three-seed accuracy mean/SD, F1 mean/SD.
scales:{T:[1.537,.274,91.69,.03,89.19,.02],S:[2.206,.380,92.14,.05,89.75,.05],M:[3.906,.644,92.62,.04,90.39,.07],L:[8.754,1.386,92.96,.03,90.81,.01]},
// Figure 3, percentage-point changes from unrounded underlying metrics.
classes:[['dry concrete slight',4.31],['wet asphalt severe',4.06],['water asphalt slight',1.96],['wet asphalt smooth',1.49],['wet concrete slight',1.18],['water concrete smooth',1.10],['water asphalt smooth',1.04],['water asphalt severe',.85],['dry concrete smooth',.84],['wet asphalt slight',.78],['dry concrete severe',.69],['wet mud',.67],['dry gravel',.64],['water concrete slight',.62],['water mud',.53],['wet concrete smooth',.46],['dry mud',.45],['dry asphalt smooth',.43],['wet concrete severe',.34],['dry asphalt severe',.15],['wet gravel',.09],['dry asphalt slight',.07],['melted snow',-.02],['ice',-.06],['fresh snow',-.11],['water gravel',-1.54],['water concrete severe',-2.25]]
};
