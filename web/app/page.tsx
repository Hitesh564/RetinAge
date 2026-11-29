import Demo from "@/components/Demo";
import Explain from "@/components/Explain";
import Hero from "@/components/Hero";
import Manifesto, { Marquee } from "@/components/Manifesto";
import Nav from "@/components/Nav";
import Pipeline from "@/components/Pipeline";
import Results from "@/components/Results";
import Science, { Footer } from "@/components/Science";
import { siteData } from "@/lib/data";

export default function Home() {
  const total = siteData.dataset?.total;
  return (
    <main>
      <Nav />
      <Hero images={total?.images ?? null} patients={total?.patients ?? null} />
      <Marquee />
      <Manifesto />
      <Pipeline healthyPatients={total?.healthy_patients ?? null} />
      <Results data={siteData} />
      <Explain data={siteData} />
      <Demo />
      <Science />
      <Footer />
    </main>
  );
}
