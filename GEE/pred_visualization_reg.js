// Out of fold validation predictions from the hurdle regressor: the share of a
// cell's 2019 wetland developed by 2024. Only cells where some wetland did
// develop are in the image, since that is the population the regressor was
// trained and scored on. Made by GEE/export_cell_predictions.py.

var asset = 'projects/<project>/assets/hurdle_reg_mlp_300m_log_share';

// pred_median is exp(model output), the per cell typical estimate. pred_mean
// multiplies in the fold's smear factor (about 1.58), which gets the average
// right but pushes most single cells over: 67% over predicted versus 50% for
// the median. For a per cell under or over map the median is the fair one.
var ESTIMATE = 'pred_median';

// The error layer is log2(predicted / actual), so 1 is 2x over, minus 1 is 2x
// under. Colors saturate at plus or minus CLIP.
var CLIP = 3;

// Ingestion often names bands b1 to b4 whatever the tif says, so rename. The
// -9999 nodata is masked by --nodata_value at ingestion.
var img    = ee.Image(asset).rename(['actual', 'pred_median', 'pred_mean', 'fold']);
var actual = img.select('actual');
var est    = img.select(ESTIMATE);

var logRatio = est.divide(actual).log().divide(Math.LN2).clamp(-CLIP, CLIP);

// ---- 2024 imagery -----------------------------------------------------------
// The labels come from NLCD 2024, and the default Google satellite basemap is
// newer than that, so it can show development that happened after the labels.
// Added first so it draws under everything else.
var FL = ee.Geometry.Rectangle([-87.7, 24.4, -79.9, 31.1]);

// Sentinel-2, every 2024 view with Cloud Score+ at or above 0.6 (mostly clear),
// median composited. 10 m, covers the whole year everywhere.
var s2_2024 = ee.ImageCollection('COPERNICUS/S2_SR_HARMONIZED')
  .filterBounds(FL)
  .filterDate('2024-01-01', '2025-01-01')
  .linkCollection(ee.ImageCollection('GOOGLE/CLOUD_SCORE_PLUS/V1/S2_HARMONIZED'), ['cs_cdf'])
  .map(function (im) { return im.updateMask(im.select('cs_cdf').gte(0.6)); })
  .median();
Map.addLayer(s2_2024, {bands: ['B4', 'B3', 'B2'], min: 0, max: 2500},
  'Sentinel-2 2024 composite, 10 m', true);

// NAIP aerial photos, about 1 m. Florida is not flown every year, so this takes
// 2024 where it exists and the nearest year elsewhere. mosaic() draws the last
// image on top, so sorting by gap from 2024, largest first, puts 2024 on top.
var naip = ee.ImageCollection('USDA/NAIP/DOQQ')
  .filterBounds(FL)
  .filterDate('2022-01-01', '2027-01-01')
  .map(function (im) {
    var year = im.date().get('year');
    return im.set({year: year, gap: ee.Number(year).subtract(2024).abs()});
  })
  .sort('gap', false);
print('NAIP tiles over Florida by year', naip.aggregate_histogram('year'));
Map.addLayer(naip.mosaic(), {bands: ['R', 'G', 'B'], min: 0, max: 255},
  'NAIP nearest to 2024, 1 m', false);

// ---- Predictions ------------------------------------------------------------
// Blue under predicted, white about right, red over predicted.
var DIVERGING = ['2166AC', '67A9CF', 'D1E5F0', 'F7F7F7', 'FDDBC7', 'EF8A62', 'B2182B'];

// Shares run from 0.01 to 1 and most sit under 0.33, so show them on a log10
// scale, minus 2 (1%) to 0 (100%).
var SHARE_VIS = {min: -2, max: 0, palette: ['440154', '3b528b', '21918c', '5ec962', 'fde725']};
Map.addLayer(actual.log10(), SHARE_VIS, 'actual share (log10)', false);
Map.addLayer(est.log10(), SHARE_VIS, ESTIMATE + ' share (log10)', false);

// Two colors only, no magnitude: over or under.
Map.addLayer(logRatio.gt(0), {min: 0, max: 1, palette: ['2166AC', 'B2182B']},
  'under (blue) or over (red)', false);

Map.addLayer(logRatio, {min: -CLIP, max: CLIP, palette: DIVERGING},
  'log2(' + ESTIMATE + ' / actual)');

Map.setCenter(-81.5, 27.8, 7);
