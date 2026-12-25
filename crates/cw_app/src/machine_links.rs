//! Pipes and shafts between placed machines (R10 Stage 1). What goes with what follows from the
//! roles of the definitions; a new machine is linked to the nearest partner that still needs it
//! within [`LINK_RANGE_M`], and the player links and parts any two by hand.

use crate::sim_industry::{IndustryTool, PIPE_CONDUCTANCE, corner_m, size_m};
use cw_core::coords::VoxelPos;
use cw_core::glam::DVec3;
use cw_data::MachineRole;
use cw_sim_chem::{IndustrySave, MachineId, MachineSave};

/// Machines link up over at most this distance between their centres, m.
pub const LINK_RANGE_M: f64 = 6.0;

/// What joins two machines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Link {
    Pipe,
    Shaft,
}

/// Which roles go together: from, to and by what.
const PARTNERS: [(MachineRole, MachineRole, Link); 5] = [
    (MachineRole::Boiler, MachineRole::Turbine, Link::Pipe),
    (MachineRole::Boiler, MachineRole::Electrolyzer, Link::Pipe),
    (MachineRole::Electrolyzer, MachineRole::Tank, Link::Pipe),
    (MachineRole::Turbine, MachineRole::Electrolyzer, Link::Shaft),
    (MachineRole::Turbine, MachineRole::Crusher, Link::Shaft),
];

/// The placed machines as the linking sees them.
struct Site<'a> {
    industry: &'a IndustryTool,
    save: IndustrySave,
}

impl<'a> Site<'a> {
    fn new(industry: &'a IndustryTool) -> Self {
        // Unlike the snapshot, this has the machines placed since the last tick.
        let save = industry.handle.to_save();
        Self { industry, save }
    }

    fn machine(&self, id: MachineId) -> Option<&MachineSave> {
        self.save.machines.iter().find(|m| m.id == id.0)
    }

    fn role(&self, m: &MachineSave) -> Option<MachineRole> {
        Some(self.industry.definitions().get(&m.kind)?.role)
    }

    fn centre_m(&self, m: &MachineSave) -> Option<DVec3> {
        let half = 0.5 * size_m(self.industry.definitions().get(&m.kind)?);
        let (x, y, z) = m.pos_voxel;
        Some(corner_m(VoxelPos::new(x, y, z)) + half.as_dvec3())
    }

    fn distance_m(&self, a: &MachineSave, b: &MachineSave) -> f64 {
        match (self.centre_m(a), self.centre_m(b)) {
            (Some(a), Some(b)) => a.distance(b),
            _ => f64::INFINITY,
        }
    }

    fn joined(&self, a: u64, b: u64) -> bool {
        let pair = |x: u64, y: u64| (x, y) == (a, b) || (y, x) == (a, b);
        self.save.pipes.iter().any(|p| pair(p.0, p.1))
            || self.save.power.iter().any(|p| pair(p.0, p.1))
    }

    /// Whether `m` is already fed by a machine of role `from`.
    fn is_fed(&self, m: &MachineSave, from: MachineRole) -> bool {
        (self.save.machines.iter()).any(|o| self.role(o) == Some(from) && self.joined(o.id, m.id))
    }

    fn join(&self, from: u64, to: u64, link: Link) {
        let (from, to) = (MachineId(from), MachineId(to));
        match link {
            Link::Pipe => (self.industry.handle).connect_pipe(from, to, PIPE_CONDUCTANCE),
            Link::Shaft => self.industry.handle.connect_power(from, to),
        }
    }
}

/// Links the machine just placed to the nearest partner of every kind that goes with it.
pub fn link_new(industry: &IndustryTool, id: MachineId) {
    let site = Site::new(industry);
    let Some(new) = site.machine(id) else {
        return;
    };
    let role = site.role(new);
    let nearest = |wanted: MachineRole, fits: &dyn Fn(&MachineSave) -> bool| {
        (site.save.machines.iter())
            .filter(|m| m.id != new.id && !m.ruptured && site.role(m) == Some(wanted) && fits(m))
            .map(|m| (site.distance_m(new, m), m.id))
            .filter(|(d, _)| *d <= LINK_RANGE_M)
            .min_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)))
            .map(|(_, id)| id)
    };
    for (from, to, link) in PARTNERS {
        if role == Some(from)
            && let Some(other) = nearest(to, &|m| !site.is_fed(m, from))
        {
            site.join(new.id, other, link);
        }
        if role == Some(to)
            && let Some(other) = nearest(from, &|_| true)
        {
            site.join(other, new.id, link);
        }
    }
}

/// Parts two linked machines, else links them the way their roles go together (any others by a
/// pipe). Returns what to tell the player.
pub fn toggle(industry: &IndustryTool, a: MachineId, b: MachineId) -> String {
    let site = Site::new(industry);
    let (Some(ma), Some(mb)) = (site.machine(a), site.machine(b)) else {
        return "that machine is gone".into();
    };
    if site.joined(ma.id, mb.id) {
        industry.handle.disconnect(a, b);
        return "link taken off".into();
    }
    let distance_m = site.distance_m(ma, mb);
    if distance_m > LINK_RANGE_M {
        return format!("too far apart: {distance_m:.1} m, at most {LINK_RANGE_M:.0} m");
    }
    let (ra, rb) = (site.role(ma), site.role(mb));
    let mut linked = false;
    for (from, to, link) in PARTNERS {
        if (ra, rb) == (Some(from), Some(to)) {
            site.join(ma.id, mb.id, link);
            linked = true;
        } else if (rb, ra) == (Some(from), Some(to)) {
            site.join(mb.id, ma.id, link);
            linked = true;
        }
    }
    if !linked {
        site.join(ma.id, mb.id, Link::Pipe);
    }
    "linked".into()
}
