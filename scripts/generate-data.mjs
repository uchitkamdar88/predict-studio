import fs from 'node:fs';
import path from 'node:path';
import * as XLSX from 'xlsx';

const ROOT = process.cwd();
const SAMPLES_DIR = path.join(ROOT, 'public', 'samples');
const FIXTURES_DIR = path.join(ROOT, 'tests', 'fixtures');

fs.mkdirSync(SAMPLES_DIR, { recursive: true });
fs.mkdirSync(FIXTURES_DIR, { recursive: true });

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function normal(rng, mean = 0, std = 1) {
  const u1 = Math.max(1e-9, rng());
  const u2 = rng();
  return mean + std * Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

// 1. Generate house_prices.csv (1,000 rows)
{
  const rng = mulberry32(101);
  const cities = [
    ['Mumbai', 1.55],
    ['Bengaluru', 1.25],
    ['Delhi', 1.3],
    ['Pune', 0.95],
    ['Hyderabad', 1.0],
    ['Chennai', 0.92],
  ];
  const hoods = ['Central', 'Suburban', 'Tech Corridor', 'Waterfront'];
  const lines = ['property_id,city,neighborhood,sqft,bedrooms,bathrooms,age_years,year_listed,has_garage,price_inr'];
  for (let i = 1; i <= 1000; i++) {
    const [city, mult] = cities[Math.floor(rng() * cities.length)];
    const hood = hoods[Math.floor(rng() * hoods.length)];
    const bedrooms = 1 + Math.floor(rng() * 4);
    const bathrooms = Math.max(1, Math.min(5, bedrooms + (rng() > 0.6 ? 1 : 0)));
    const sqft = Math.round(620 + bedrooms * 340 + normal(rng, 180, 140));
    const age = Math.max(0, Math.round(rng() * 22));
    const year = 2021 + Math.floor(rng() * 5);
    const garage = rng() > 0.35 ? 'Yes' : 'No';
    const hoodMult = hood === 'Waterfront' ? 1.22 : hood === 'Central' ? 1.15 : hood === 'Tech Corridor' ? 1.08 : 0.9;
    const rawPrice =
      (sqft * 9800 * mult * hoodMult +
        bedrooms * 450000 +
        (garage === 'Yes' ? 350000 : 0) -
        age * 95000 +
        (year - 2021) * 420000) *
      (1 + normal(rng, 0, 0.045));
    const price = Math.max(1800000, Math.round(rawPrice / 10000) * 10000);
    lines.push(`PROP-${10000 + i},${city},${hood},${sqft},${bedrooms},${bathrooms},${age},${year},${garage},${price}`);
  }
  fs.writeFileSync(path.join(SAMPLES_DIR, 'house_prices.csv'), lines.join('\n'), 'utf8');
}

// 2. Generate restaurant_sales.csv (1,000 rows)
{
  const rng = mulberry32(202);
  const branches = [
    ['Indiranagar', 1.25],
    ['Bandra', 1.35],
    ['Connaught Place', 1.3],
    ['Jubilee Hills', 1.1],
    ['Koregaon Park', 1.0],
  ];
  const cuisines = ['Modern Indian', 'Italian', 'Pan-Asian', 'Continental'];
  const lines = ['batch_id,date,branch,cuisine_type,marketing_spend,footfall,avg_ticket_inr,weekend,daily_revenue_inr'];
  const start = Date.UTC(2024, 0, 1);
  for (let i = 0; i < 1000; i++) {
    const d = new Date(start + (i % 400) * 86400000);
    const isoDate = d.toISOString().slice(0, 10);
    const dow = d.getUTCDay();
    const isWeekend = dow === 0 || dow === 5 || dow === 6;
    const [branch, bMult] = branches[Math.floor(rng() * branches.length)];
    const cuisine = cuisines[Math.floor(rng() * cuisines.length)];
    const mkt = Math.round(2500 + rng() * 14000);
    const footfall = Math.max(25, Math.round((85 + mkt * 0.0085) * bMult * (isWeekend ? 1.32 : 0.92) + normal(rng, 0, 12)));
    const avgTicket = Math.round((680 + (cuisine === 'Modern Indian' ? 120 : 60) + normal(rng, 0, 55)) * bMult);
    const revenue = Math.max(15000, Math.round(footfall * avgTicket * (1 + normal(rng, 0, 0.04))));
    lines.push(`ORD-${i + 1},${isoDate},${branch},${cuisine},${mkt},${footfall},${avgTicket},${isWeekend ? 'Yes' : 'No'},${revenue}`);
  }
  fs.writeFileSync(path.join(SAMPLES_DIR, 'restaurant_sales.csv'), lines.join('\n'), 'utf8');
}

// 3. Edge-case fixtures
fs.writeFileSync(path.join(FIXTURES_DIR, 'empty.csv'), '', 'utf8');
fs.writeFileSync(path.join(FIXTURES_DIR, 'header_only.csv'), 'Model,City,Price,Units_Sold\n', 'utf8');
fs.writeFileSync(path.join(FIXTURES_DIR, 'one_row.csv'), 'Model,City,Price,Units_Sold\n3 Series,Delhi,4500000,25\n', 'utf8');

{
  const rows = ['feature_a,feature_b,category,target'];
  for (let i = 1; i <= 15; i++) {
    rows.push(`${i * 10},${i * 2 + 5},${i % 2 === 0 ? 'A' : 'B'},${i * 30 + 7}`);
  }
  fs.writeFileSync(path.join(FIXTURES_DIR, 'tiny_15_rows.csv'), rows.join('\n'), 'utf8');
}

fs.writeFileSync(
  path.join(FIXTURES_DIR, 'no_numeric.csv'),
  'city,segment,notes,status\nDelhi,Luxury,VIP showroom,Active\nMumbai,Executive,Downtown,Active\nPune,Compact,New dealer,Inactive\n',
  'utf8',
);

{
  const rows = ['id,all_empty,x,y'];
  for (let i = 1; i <= 40; i++) {
    rows.push(`${i},,${i * 2},${i * 6 + 3}`);
  }
  fs.writeFileSync(path.join(FIXTURES_DIR, 'all_null_col.csv'), rows.join('\n'), 'utf8');
}

{
  const rows = ['x1,x2,target'];
  for (let i = 1; i <= 40; i++) {
    rows.push(`${i},${i * 3},100`);
  }
  fs.writeFileSync(path.join(FIXTURES_DIR, 'constant_target.csv'), rows.join('\n'), 'utf8');
}

{
  const bom = '\uFEFF';
  const content =
    bom +
    'name ,name ,,café_score,notes,target\n' +
    ' Alpha , Beta ,drop1,10,"line1\nline2",25\n' +
    ' Gamma , Delta ,drop2,20,"ok",45\n' +
    ' Alpha , Delta ,drop3,30,"fine",65\n'.repeat(12);
  fs.writeFileSync(path.join(FIXTURES_DIR, 'messy_headers.csv'), content, 'utf8');
}

{
  const rows = ['city;spend;visitors;sales'];
  for (let i = 1; i <= 45; i++) {
    rows.push(`City${i % 4};${i * 100};${i * 3};${i * 5 + 2}`);
  }
  fs.writeFileSync(path.join(FIXTURES_DIR, 'semicolon.csv'), rows.join('\n'), 'utf8');
}

{
  const rows = ['city\tspend\tvisitors\tsales'];
  for (let i = 1; i <= 45; i++) {
    rows.push(`Zone${i % 3}\t${i * 120}\t${i * 4}\t${i * 6 + 1}`);
  }
  fs.writeFileSync(path.join(FIXTURES_DIR, 'tab_delimited.tsv'), rows.join('\n'), 'utf8');
}

{
  // Latin-1 encoded bytes (é = 0xe9, £ = 0xa3)
  const latin1Str =
    'item,region,price,units\n' +
    Array.from({ length: 35 }, (_, i) => `Café-${i % 5},Zürich,£${100 + i * 5},${10 + i * 2}`).join('\n');
  fs.writeFileSync(path.join(FIXTURES_DIR, 'latin1.csv'), Buffer.from(latin1Str, 'latin1'));
}

fs.writeFileSync(path.join(FIXTURES_DIR, 'corrupted.xlsx'), Buffer.from('NOT_A_VALID_ZIP_XLSX_FILE_123456789'));

{
  const wb = XLSX.utils.book_new();
  const s1 = XLSX.utils.json_to_sheet(
    Array.from({ length: 40 }, (_, i) => ({
      product: `Item-${i % 4}`,
      price: 1000 + i * 50,
      ad_spend: 200 + i * 25,
      revenue: 5000 + i * 180,
    })),
  );
  const s2 = XLSX.utils.json_to_sheet(
    Array.from({ length: 35 }, (_, i) => ({
      employee_id: `E-${i + 1}`,
      tenure_years: (i % 10) + 1,
      salary_inr: 600000 + i * 40000,
      attrition: i % 4 === 0 ? 'Yes' : 'No',
    })),
  );
  XLSX.utils.book_append_sheet(wb, s1, 'Retail_Sales');
  XLSX.utils.book_append_sheet(wb, s2, 'HR_Attrition');
  XLSX.writeFile(wb, path.join(FIXTURES_DIR, 'multisheet.xlsx'));
}

{
  const rng = mulberry32(303);
  const lines = ['age,income,credit_score,debt_ratio,approved'];
  for (let i = 0; i < 120; i++) {
    const age = 22 + Math.floor(rng() * 40);
    const income = Math.round(35000 + rng() * 140000);
    const score = Math.round(520 + rng() * 300);
    const debt = Number((0.08 + rng() * 0.55).toFixed(2));
    const approved = score > 670 && debt < 0.42 ? 'Yes' : 'No';
    lines.push(`${age},${income},${score},${debt},${approved}`);
  }
  fs.writeFileSync(path.join(FIXTURES_DIR, 'classification_binary.csv'), lines.join('\n'), 'utf8');
}

{
  const lines = ['x1,x2,label'];
  for (let i = 0; i < 60; i++) {
    const label = i < 55 ? 'Common' : 'Rare';
    lines.push(`${i},${i * 2},${label}`);
  }
  fs.writeFileSync(path.join(FIXTURES_DIR, 'classification_imbalanced.csv'), lines.join('\n'), 'utf8');
}

{
  const lines = ['x1,x2,target'];
  for (let i = 0; i < 45; i++) {
    const tgt = i % 7 === 0 ? '' : String(i * 4 + 10);
    lines.push(`${i},${i * 2},${tgt}`);
  }
  fs.writeFileSync(path.join(FIXTURES_DIR, 'missing_target.csv'), lines.join('\n'), 'utf8');
}

{
  const lines = ['order_date,revenue,discount_pct,vip,cost,units'];
  for (let i = 0; i < 50; i++) {
    const dateFmt =
      i % 3 === 0
        ? `2024-0${(i % 9) + 1}-15`
        : i % 3 === 1
          ? `15/0${(i % 9) + 1}/2024`
          : `Jan ${(i % 20) + 10}, 2024`;
    const rev = `₹${(1200 + i * 150).toLocaleString('en-US')}`;
    const pct = `${(5 + (i % 15) * 0.5).toFixed(1)}%`;
    const vip = i % 2 === 0 ? 'yes' : 'no';
    const cost = i % 10 === 0 ? -250 : 400 + i * 40;
    const units = 10 + i * 2;
    lines.push(`"${dateFmt}","${rev}",${pct},${vip},${cost},${units}`);
  }
  fs.writeFileSync(path.join(FIXTURES_DIR, 'currency_percent_dates.csv'), lines.join('\n'), 'utf8');
}

fs.writeFileSync(
  path.join(FIXTURES_DIR, 'bad_bulk.csv'),
  'wrong_col_1,wrong_col_2\nfoo,bar\n',
  'utf8',
);

console.log('Generated samples and edge-case fixtures successfully.');
