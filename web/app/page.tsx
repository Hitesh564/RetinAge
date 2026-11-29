import Cursor from "@/components/Cursor";
import Demo from "@/components/Demo";
import Explain from "@/components/Explain";
import Hero from "@/components/Hero";
import Hud from "@/components/Hud";
import Manifesto, { Marquee } from "@/components/Manifesto";
import Nav from "@/components/Nav";
import Preloader from "@/components/Preloader";
import Results from "@/components/Results";
import Science, { Footer } from "@/components/Science";
import Stage from "@/components/Stage";
import Story from "@/components/Story";
import { siteData } from "@/lib/data";

export default function Home() {
  const total = siteData.dataset?.total;
  return (
    <>
      <Preloader />
      <Stage />
      <Hud />
      <Cursor />
      <Nav />
      <main className="relative z-10">
        <Hero images={total?.images ?? null} patients={total?.patients ?? null} />
        <Marquee />
        <Manifesto />
        <Story data={siteData} />
        <Results data={siteData} />
        <Explain data={siteData} />
        <Demo />
        <Science />
        <Footer />
      </main>
    </>
  );
}
