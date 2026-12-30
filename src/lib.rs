use std::f64::consts;
use std::io::{Error, ErrorKind};
use ndarray::Array;
use hifitime::prelude::*;
use fitsio::FitsFile;
use fitsio::tables::{ColumnDescription, ColumnDataType};
use indicatif::{ProgressBar, ProgressStyle};

mod kernel;
pub mod bisect;
#[cfg(feature = "python")]
mod python;

pub const R2D: f64 = 180./consts::PI;
pub const D2R: f64 = consts::PI/180.;
pub const CTHETA_MIN: f64 = 0.5;
pub const TLTRF_MET_REF: f64 = 94608001.0; // 2016-01-01 in seconds from 2013-01-01


////////////////////////
// sc loader
////////////////////////
// #[derive(Default)]
pub struct Spacecraft {
    pub tstart:  Vec<f64>,
    pub tstop:   Vec<f64>,
    pub ra_x:    Vec<f64>,
    pub ra_y:    Vec<f64>,
    pub ra_z:    Vec<f64>,
    pub dec_x:   Vec<f64>,
    pub dec_y:   Vec<f64>,
    pub dec_z:   Vec<f64>,
    pub ra_zth:  Vec<f64>,
    pub dec_zth: Vec<f64>,
    pub lvtime:  Vec<f64>,
    pub in_saa:  Vec<bool>,
}

impl Spacecraft {

    #[inline]
    pub fn len(&self) -> usize {
        self.tstart.len()
    }

    pub fn read_file(scfile: &str) -> Result<Self, fitsio::errors::Error> {
        let mut fptr = match FitsFile::open(scfile) {
            Ok(ptr) => ptr,
            Err(_) => panic!("scfile not found: {} (path={})", scfile, std::env::current_dir().unwrap().display()),
        };
        // fptr.pretty_print()?; // show fitsinfo
        let hdu = fptr.hdu("SC_DATA")?;

        // read data
        let myobj = Self{
            tstart : hdu.read_col(&mut fptr, "START")?,
            tstop  : hdu.read_col(&mut fptr, "STOP")?,
            ra_x   : hdu.read_col(&mut fptr, "RA_SCX")?,
            ra_y   : hdu.read_col(&mut fptr, "RA_SCY")?,
            ra_z   : hdu.read_col(&mut fptr, "RA_SCZ")?,
            dec_x  : hdu.read_col(&mut fptr, "DEC_SCX")?,
            dec_y  : hdu.read_col(&mut fptr, "DEC_SCY")?,
            dec_z  : hdu.read_col(&mut fptr, "DEC_SCZ")?,
            ra_zth : hdu.read_col(&mut fptr, "RA_ZENITH")?,
            dec_zth: hdu.read_col(&mut fptr, "DEC_ZENITH")?,
            lvtime : hdu.read_col(&mut fptr, "LIVETIME")?,
            in_saa : hdu.read_col(&mut fptr, "IN_SAA")?,
        };

        Ok(myobj)
    }
}


////////////////////////
// gti loader
////////////////////////
// #[derive(Default)]
pub struct GoodTimeIntervals {
    pub tgstart: Vec<f64>,
    pub tgstop : Vec<f64>,
    pub isfd64: Vec<bool>,
}

impl GoodTimeIntervals {

    #[inline]
    pub fn len(&self) -> usize {
        self.tgstart.len()
    }

    pub fn read_file(evfile: &str) -> Result<Self, fitsio::errors::Error> {
        let mut fptr = match FitsFile::open(evfile) {
            Ok(ptr) => ptr,
            Err(_) => panic!("evfile not found: {} (path={})", evfile, std::env::current_dir().unwrap().display()),
        };
        // fptr.pretty_print()?; // show fitsinfo
        let hdu = fptr.hdu("GTI")?;

        let myobj = Self{
            tgstart: hdu.read_col(&mut fptr, "START")?,
            tgstop : hdu.read_col(&mut fptr, "STOP")?,
            isfd64 : hdu.read_col(&mut fptr, "FD")?.iter().map(|v:&i32| *v==64).collect(),
        };

        Ok(myobj)
    }
}


////////////////////////
// Healpix coordinates
////////////////////////
// #[derive(Default)]
pub struct HealpixCoordinates {
    pub order: u8,
    pub nside: u32,
    pub npix: u64,
    pub ras_r: Vec<f64>,
    pub decs_r: Vec<f64>,
}

impl HealpixCoordinates {

    #[inline]
    pub fn len(&self) -> usize {
        self.npix.try_into().unwrap()
    }

    pub fn init_with_order(order: u8) -> Result<Self, Box<dyn std::error::Error>> {
        let npix: u64 = 12*(2_u64.pow((order*2).into()));
        let mut ras_r: Vec<f64> = Vec::with_capacity(npix.try_into()?);
        let mut decs_r: Vec<f64> = Vec::with_capacity(npix.try_into()?);

        let nestobj = cdshealpix::nested::get(order);
        for ipix in 0..npix {
            let (ra_r, dec_r) = nestobj.center(ipix);
            ras_r.push(ra_r);
            decs_r.push(dec_r);
        }

        let myobj = Self {
            order: order,
            nside: 2_u32.pow(order.into()),
            npix: npix,
            ras_r: ras_r,
            decs_r: decs_r,
        };

        Ok(myobj)
    }

    #[inline]
    pub fn get_ras_deg(&self) -> Vec<f64> {
        self.ras_r.iter().map(|v| v*R2D).collect()
    }

    #[inline]
    pub fn get_decs_deg(&self) -> Vec<f64> {
        self.decs_r.iter().map(|v| v*R2D).collect()
    }

}


////////////////////////
// dpltcube main
////////////////////////
pub fn get_time_str() -> String {
    let dt = chrono::Local::now();
    dt.format("%Y-%m-%d %H:%M:%S").to_string()
}

pub fn ltcube_main(scfile: &str, evfile: &str, outfile: &str,
    order: u32, nthetabins: usize, nphibins: usize, zmin: f64, zmax: f64, nthreads: usize, lincth: bool)
    -> Result<(), Box<dyn std::error::Error>>
{
    println!("[{}] ==== {} ver. {} ====", get_time_str(), env!("CARGO_PKG_NAME"), env!("CARGO_PKG_VERSION"));
    // echo the input params
    let ncpus = num_cpus::get();
    let nthr = nthreads.max(1).min(ncpus);
    println!("[{}] scfile={} evfile={} outfile={} lincth={} order={} thetabins={} phibins={} zmin={} zmax={} nthreads={}",
            get_time_str(), scfile, evfile, outfile, lincth, order, nthetabins, nphibins, zmin, zmax, nthr);
    assert!(nthetabins>=1 && nphibins>=1);

    // read files
    println!("[{}] loading sc file ...", get_time_str());
    let scobj = Spacecraft::read_file(scfile)?;
    let nsc = scobj.len();
    if nsc == 0 {
        return Err(Box::new(Error::new(ErrorKind::InvalidData, "empty scfile")));
    }

    println!("[{}] loading ev file ...", get_time_str());
    let gtiobj = GoodTimeIntervals::read_file(evfile)?;
    let ngti = gtiobj.len();
    if ngti == 0 {
        return Err(Box::new(Error::new(ErrorKind::InvalidData, "empty gti list")));
    }

    let (gtimin, gtimax): (f64, f64) = (gtiobj.tgstart[0], gtiobj.tgstop[ngti-1]);
    if gtimin<scobj.tstart[0] || gtimax>scobj.tstop[nsc-1] {
        let errstr = format!("SC file ({}--{}) must cover the entire GTI ({}--{})",
                scobj.tstart[0], scobj.tstop[nsc-1], gtimin, gtimax);
        return Err(Box::new(Error::new(ErrorKind::InvalidData, errstr)));
    }

    // create data
    println!("[{}] preparing miscellaneous information ...", get_time_str());
    let hpxobj = HealpixCoordinates::init_with_order(order.try_into()?)?;
    let npix = hpxobj.len();

    let cthetabounds = if lincth {
        Array::linspace(CTHETA_MIN, 1., nthetabins+1)
    } else {
        Array::linspace(1., 0., nthetabins+1).map(|v| 1.-(1.-CTHETA_MIN)*v*v)
    }.to_vec();
    let phibounds = Array::linspace(0., 360., nphibins+1).to_vec();
    // println!("{:?}", cthetabounds);
    // println!("{:?}", phibounds);

    let size = npix.checked_mul(nphibins).and_then(|n| n.checked_mul(nthetabins))
        .ok_or_else(|| Error::new(ErrorKind::InvalidInput, "cube size overflow"))?;
    let mut ltfd08 = vec![0.; size];
    let mut ltfd64 = vec![0.; size];
    let mut lttint = vec![0.; size];
    let mut lttint8 = vec![0.; size];

    // find the min/max index
    println!("[{}] calculating ltcube ...", get_time_str());
    let stopwatch = std::time::Instant::now();

    let (tmin, tmax) = (gtimin, gtimax);
    let first = scobj.tstop.partition_point(|&t| t <= tmin);
    let end = scobj.tstart.partition_point(|&t| t < tmax);
    let workers = nthr.min(npix);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(workers).build()?;
    let progress = ProgressBar::new(end.saturating_sub(first) as u64);
    progress.set_style(ProgressStyle::with_template(
        "Livetime [{elapsed_precise}] {bar:40.cyan/blue} {percent:>3}% ETA {eta_precise}",
    )?);
    let bins = kernel::Binning::new(nthetabins, nphibins, lincth, zmin, zmax);
    let lttot = pool.install(|| bins.integrate(
        &scobj, &gtiobj, &hpxobj,
        [&mut ltfd08, &mut ltfd64, &mut lttint, &mut lttint8],
        &progress,
    ));
    progress.finish();
    drop(pool);

    let dtime = stopwatch.elapsed();
    println!("[{}] >>> runtime = {:?} x {}, livetime = {} sec <<<", get_time_str(), dtime, workers, lttot);

    // create a new file & remove duplicated one
    match std::fs::metadata(outfile) {
        Ok(_) => {
            println!("[{}] remove the existing output file: {}", get_time_str(), outfile);
            std::fs::remove_file(outfile)
        },
        _ => Ok(()),
    }?;
    let mut fptr = FitsFile::create(outfile).open()?;

    // ext0
    let who = whoami::username();
    let timestr = get_time_str();
    println!("[{}] preparing save data ...", timestr);

    let hdu0 = fptr.primary_hdu()?;
    hdu0.write_key(&mut fptr, "TELESCOP", "DAMPE")?;
    hdu0.write_key(&mut fptr, "PHFILE", evfile)?;
    hdu0.write_key(&mut fptr, "SCFILE", scfile)?;
    hdu0.write_key(&mut fptr, "CREATOR", (who.clone(), timestr.clone()))?;
    hdu0.write_key(&mut fptr, "HISTORY", format!("dpltrs ver. {}", env!("CARGO_PKG_VERSION")))?;
    hdu0.write_key(&mut fptr, "HISTORY", format!("DT = {} [sec] x {}", dtime.as_secs_f32(), workers))?;

    // ext1
    let nvec: usize = nthetabins*nphibins;
    let col1 = ColumnDescription::new("LL").with_type(ColumnDataType::Float).that_repeats(nvec).create()?;
    let col2 = ColumnDescription::new("HL").with_type(ColumnDataType::Float).that_repeats(nvec).create()?;
    let col3 = ColumnDescription::new("TINT").with_type(ColumnDataType::Float).that_repeats(nvec).create()?;
    let col4 = ColumnDescription::new("TINTLL").with_type(ColumnDataType::Float).that_repeats(nvec).create()?;
    let col5 = ColumnDescription::new("RA").with_type(ColumnDataType::Float).create()?;
    let col6 = ColumnDescription::new("DEC").with_type(ColumnDataType::Float).create()?;
    let des1 = [col1, col2, col3, col4, col5, col6];
    let hdu1 = fptr.create_table("EXPOSURE".to_string(), &des1)?;

    hdu1.write_col(&mut fptr, "LL", &ltfd08)?;
    hdu1.write_col(&mut fptr, "HL", &ltfd64)?;
    hdu1.write_col(&mut fptr, "TINT", &lttint)?;
    hdu1.write_col(&mut fptr, "TINTLL", &lttint8)?;
    hdu1.write_col(&mut fptr, "RA", &hpxobj.get_ras_deg())?;
    hdu1.write_col(&mut fptr, "DEC", &hpxobj.get_decs_deg())?;

    hdu1.write_key(&mut fptr, "TELESCOP", "DAMPE")?;
    hdu1.write_key(&mut fptr, "ZMIN", (zmin, "deg, minimum zenith angle"))?;
    hdu1.write_key(&mut fptr, "ZMAX", (zmax, "deg, maximum zenith angle"))?;
    hdu1.write_key(&mut fptr, "COORDSYS", "CEL")?;
    hdu1.write_key(&mut fptr, "RADECSYS", ("FK5", "J2000"))?;
    hdu1.write_key(&mut fptr, "PIXTYPE", "HEALPIX")?;
    hdu1.write_key(&mut fptr, "INDXSCHM", "IMPLICIT")?;
    hdu1.write_key(&mut fptr, "ORDERING", "NESTED")?;
    hdu1.write_key(&mut fptr, "ORDER", hpxobj.order)?;
    hdu1.write_key(&mut fptr, "NSIDE", hpxobj.nside)?;
    hdu1.write_key(&mut fptr, "FIRSTPIX", 0)?;
    hdu1.write_key(&mut fptr, "LASTPIX", hpxobj.npix-1)?;
    hdu1.write_key(&mut fptr, "TIMESYS", "TT")?;
    hdu1.write_key(&mut fptr, "TIMEUNIT", "s")?;
    hdu1.write_key(&mut fptr, "LIVETIME", (lttot, "sec"))?;

    let treftai = Epoch::from_gregorian_utc_hms(2013, 1, 1, 0, 0, 0).to_time_scale(hifitime::TimeScale::TAI);
    let tlttai = treftai + hifitime::Duration::from_seconds(TLTRF_MET_REF);
    let tmintai = treftai + hifitime::Duration::from_seconds(tmin);
    let tmaxtai = treftai + hifitime::Duration::from_seconds(tmax);
    hdu1.write_key(&mut fptr, "TLTRFMET", (TLTRF_MET_REF, tlttai.to_gregorian_str(hifitime::TimeScale::UTC)))?;
    hdu1.write_key(&mut fptr, "TSTART", (tmin, tmintai.to_gregorian_str(hifitime::TimeScale::UTC)))?;
    hdu1.write_key(&mut fptr, "TSTOP", (tmax, tmaxtai.to_gregorian_str(hifitime::TimeScale::UTC)))?;
    hdu1.write_key(&mut fptr, "CREATOR", (who.clone(), timestr.clone()))?;

    // ext2
    let col21 = ColumnDescription::new("CTHETA_MIN").with_type(ColumnDataType::Float).create()?;
    let col22 = ColumnDescription::new("CTHETA_MAX").with_type(ColumnDataType::Float).create()?;
    let des2 = [col21, col22];
    let hdu2 = fptr.create_table("CTHETABOUNDS".to_string(), &des2)?;

    hdu2.write_col(&mut fptr, "CTHETA_MIN", &cthetabounds[0..nthetabins])?;
    hdu2.write_col(&mut fptr, "CTHETA_MAX", &cthetabounds[1..nthetabins+1])?;

    hdu2.write_key(&mut fptr, "TELESCOP", "DAMPE")?;
    hdu2.write_key(&mut fptr, "CTHBINAL", if lincth {("LIN", "linear")} else {("SQ", "squared")})?;
    hdu2.write_key(&mut fptr, "CTHMIN", CTHETA_MIN)?;
    hdu2.write_key(&mut fptr, "NCTHBIN", nthetabins as u32)?;
    hdu2.write_key(&mut fptr, "CREATOR", (who.clone(), timestr.clone()))?;

    // ext3
    let col31 = ColumnDescription::new("PHI_MIN").with_type(ColumnDataType::Float).create()?;
    let col32 = ColumnDescription::new("PHI_MAX").with_type(ColumnDataType::Float).create()?;
    let des3 = [col31, col32];
    let hdu3 = fptr.create_table("PHIBOUNDS".to_string(), &des3)?;

    hdu3.write_col(&mut fptr, "PHI_MIN", &phibounds[0..nphibins])?;
    hdu3.write_col(&mut fptr, "PHI_MAX", &phibounds[1..nphibins+1])?;

    hdu3.write_key(&mut fptr, "TELESCOP", "DAMPE")?;
    hdu3.write_key(&mut fptr, "SCAXIS", "-X-Y-Z")?;
    hdu3.write_key(&mut fptr, "NPHIBIN", nphibins as u32)?;
    hdu3.write_key(&mut fptr, "PHIBINAL", ("LIN", "linear"))?;
    hdu3.write_key(&mut fptr, "CREATOR", (who.clone(), timestr.clone()))?;

    println!("[{}] done", get_time_str());
    Ok(())
}
