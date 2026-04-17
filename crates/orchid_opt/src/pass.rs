//! Pass abstraction shared by optimization tiers.

use orchid_ir::SymbolGraph;

pub trait Pass {
    fn run(&self, graph: &mut SymbolGraph);
}

#[cfg(test)]
mod tests {
    use super::Pass;
    use orchid_ir::SymbolGraph;

    struct NoopPass;

    impl Pass for NoopPass {
        fn run(&self, _graph: &mut SymbolGraph) {}
    }

    #[test]
    fn pass_trait_can_be_implemented() {
        let mut graph = SymbolGraph::new();
        NoopPass.run(&mut graph);
        assert!(graph.symbols().is_empty());
    }
}
